"""
mri_velocity_pipeline.py
========================
Improved AAA Cine-MRI Velocity Field Reconstruction Pipeline
Extension of Soulami (2024), addresses all three stated limitations:
  1. Manual segmentation → U-Net automated segmentation
  2. PLK sparse flow → RAFT dense optical flow
  3. No PC-MRI comparison → quantitative Pearson / Bland-Altman validation

Dependencies:
    pip install torch torchvision numpy scipy scikit-image opencv-python \
                matplotlib tqdm

For RAFT, clone the official repo and install:
    git clone https://github.com/princeton-vl/RAFT.git
    pip install -e RAFT/

Usage:
    # Generate synthetic dataset
    python mri_velocity_pipeline.py --mode simulate --n 60 --out_dir ./data

    # Train U-Net segmentation
    python mri_velocity_pipeline.py --mode train_seg --data_dir ./data

    # Fine-tune RAFT on MRI data
    python mri_velocity_pipeline.py --mode finetune_raft --data_dir ./data \
                                    --raft_weights raft-things.pth

    # Run full pipeline on a sequence
    python mri_velocity_pipeline.py --mode infer \
                                    --seg_weights ./weights/unet_best.pth \
                                    --raft_weights ./weights/raft_mri.pth \
                                    --sequence ./data/test_seq.npy

    # Demo (no weights required)
    python mri_velocity_pipeline.py --mode demo

License: MIT
"""

import argparse
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from scipy.ndimage import gaussian_filter
from scipy.stats import pearsonr
from scipy.signal import find_peaks
from skimage.draw import ellipse as sk_ellipse
from skimage.measure import find_contours, EllipseModel
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# ===========================================================================
# 1. U-NET FOR AORTIC LUMEN SEGMENTATION
# ===========================================================================

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.block(x)


class UNet(nn.Module):
    """
    U-Net for aortic lumen binary segmentation.
    Input : (B, 1, H, W) normalised cine-MRI frame
    Output: (B, 1, H, W) soft lumen probability in [0,1]
    """
    def __init__(self, in_ch=1, out_ch=1, features=(64,128,256,512)):
        super().__init__()
        self.pool = nn.MaxPool2d(2, 2)
        self.enc  = nn.ModuleList()
        ch = in_ch
        for f in features:
            self.enc.append(DoubleConv(ch, f)); ch = f
        self.bottleneck = DoubleConv(features[-1], features[-1]*2)
        self.ups  = nn.ModuleList()
        self.decs = nn.ModuleList()
        ch = features[-1]*2
        for f in reversed(features):
            self.ups.append(nn.ConvTranspose2d(ch, f, 2, stride=2))
            self.decs.append(DoubleConv(f*2, f)); ch = f
        self.final = nn.Conv2d(features[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for enc in self.enc:
            x = enc(x); skips.append(x); x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.ups, self.decs, reversed(skips)):
            x = up(x)
            if x.shape != skip.shape:
                x = F.interpolate(x, size=skip.shape[2:])
            x = dec(torch.cat([skip, x], dim=1))
        return torch.sigmoid(self.final(x))


class BCEDiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__(); self.bce = nn.BCELoss(); self.eps = eps
    def forward(self, pred, target):
        inter = (pred * target).sum(dim=(1,2,3))
        union = pred.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))
        dice  = 1 - (2*inter + self.eps) / (union + self.eps)
        return self.bce(pred, target) + dice.mean()


# ===========================================================================
# 2. SYNTHETIC CINE-MRI DATASET
# ===========================================================================

class SyntheticMRIDataset(Dataset):
    """
    Generates realistic simulated cine-MRI frames of the aortic lumen
    with corresponding binary segmentation masks.

    MRI texture model:
      - Background: Rician-distributed low-intensity tissue
      - Lumen: bright (0.6–0.85), mildly inhomogeneous
      - Wall: intermediate (0.35–0.55)
    """
    def __init__(self, n=200, img_size=256, augment=True, seed=0):
        np.random.seed(seed)
        self.augment = augment
        self.samples = [self._gen(img_size) for _ in range(n)]

    def _gen(self, S=256):
        ry = int(np.random.uniform(0.16, 0.25)*S)
        rx = int(np.random.uniform(0.16, 0.27)*S)
        cy = int(np.random.uniform(0.40, 0.60)*S)
        cx = int(np.random.uniform(0.40, 0.60)*S)
        wt = int(np.random.uniform(0.022, 0.038)*S)

        # Background MRI noise (approximate Rician at moderate SNR)
        img = np.random.rayleigh(0.06, (S,S)).astype(np.float32)
        img = gaussian_filter(img, sigma=1.8)

        # Lumen (bright)
        rr, cc = sk_ellipse(cy, cx, ry, rx, shape=(S,S))
        lum = np.zeros((S,S), bool); lum[rr,cc]=True
        img[lum] = np.random.uniform(0.60, 0.85, lum.sum())

        # Wall ring
        rr2,cc2 = sk_ellipse(cy, cx, ry+wt, rx+wt, shape=(S,S))
        wall_m = np.zeros((S,S), bool); wall_m[rr2,cc2]=True
        ring = wall_m & ~lum
        img[ring] = np.random.uniform(0.35, 0.55, ring.sum())
        img = np.clip(img, 0, 1)

        # Return (1,S,S) tensors
        return img[None].astype(np.float32), lum[None].astype(np.float32)

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        img, mask = [torch.from_numpy(x.copy()) for x in self.samples[idx]]
        if self.augment:
            if torch.rand(1) > 0.5: img = torch.flip(img,[2]); mask = torch.flip(mask,[2])
            if torch.rand(1) > 0.5: img = torch.flip(img,[1]); mask = torch.flip(mask,[1])
            img = (img * torch.empty(1).uniform_(0.85, 1.15)).clamp(0,1)
            img = (img + torch.randn_like(img)*0.025).clamp(0,1)
        return {'image': img, 'mask': mask}


# ===========================================================================
# 3. SYNTHETIC SEQUENCE GENERATOR (with GT velocity fields)
# ===========================================================================

class SyntheticSequenceGenerator:
    """
    Generates cine-MRI sequences with known ground-truth displacement fields
    for velocity tracking validation.
    """
    def __init__(self, n_frames=25, img_size=256, pixel_spacing_mm=0.15,
                 t_rr=1.0):
        self.T        = n_frames
        self.S        = img_size
        self.spx      = pixel_spacing_mm
        self.dt       = t_rr / n_frames
        self.t_axis   = np.linspace(0, t_rr, n_frames)

    def cardiac_displacement(self, t, amp_px=3.5, peak_t=0.22):
        """Physiological radial displacement waveform (mm → pixels)."""
        return amp_px * np.exp(-35*(t - peak_t)**2) * np.sin(np.pi*t/0.85)

    def generate(self, seed=0):
        """
        Returns:
          frames : (T, S, S) float32 cine-MRI sequence
          gt_flow: (T, S, S, 2) ground-truth displacement fields (pixels)
          gt_vel : (T,) mean lumen velocity (mm/s)
          lum_mask: (S, S) bool — lumen mask at frame 0
        """
        np.random.seed(seed)
        S, T = self.S, self.T

        # Fixed geometry
        ry0 = int(np.random.uniform(0.17, 0.24)*S)
        rx0 = int(np.random.uniform(0.17, 0.26)*S)
        cy  = int(np.random.uniform(0.42, 0.58)*S)
        cx  = int(np.random.uniform(0.42, 0.58)*S)
        wt  = int(np.random.uniform(0.024, 0.036)*S)

        frames   = np.zeros((T, S, S), np.float32)
        gt_flow  = np.zeros((T, S, S, 2), np.float32)
        gt_vel   = np.zeros(T, np.float32)

        # Generate lumen mask at frame 0
        rr0,cc0 = sk_ellipse(cy, cx, ry0, rx0, shape=(S,S))
        lum0    = np.zeros((S,S), bool); lum0[rr0,cc0]=True

        for t in range(T):
            d     = self.cardiac_displacement(self.t_axis[t])
            ry_t  = ry0 + d; rx_t = rx0 + d*0.8  # slight anisotropy

            img = np.random.rayleigh(0.06, (S,S)).astype(np.float32)
            img = gaussian_filter(img, sigma=1.6)
            rr,cc = sk_ellipse(cy, cx, int(ry_t), int(rx_t), shape=(S,S))
            lum_t = np.zeros((S,S), bool); lum_t[rr,cc]=True
            rr2,cc2 = sk_ellipse(cy, cx, int(ry_t)+wt, int(rx_t)+wt, shape=(S,S))
            wall_t = np.zeros((S,S), bool); wall_t[rr2,cc2]=True
            ring_t = wall_t & ~lum_t
            img[lum_t]  = np.random.uniform(0.62, 0.84, lum_t.sum())
            img[ring_t] = np.random.uniform(0.36, 0.54, ring_t.sum())
            frames[t]   = np.clip(img, 0, 1)

            # GT displacement: radial expansion/contraction from centroid
            if t > 0:
                d_prev = self.cardiac_displacement(self.t_axis[t-1])
                ys, xs = np.mgrid[0:S, 0:S]
                dr = (d - d_prev)  # displacement magnitude this step
                dy_field = dr * (ys - cy) / (np.sqrt((ys-cy)**2+(xs-cx)**2+1e-6))
                dx_field = dr * (xs - cx) / (np.sqrt((ys-cy)**2+(xs-cx)**2+1e-6))
                gt_flow[t,:,:,0] = dx_field * lum0
                gt_flow[t,:,:,1] = dy_field * lum0
                flow_mag = np.sqrt(dx_field**2 + dy_field**2)
                gt_vel[t] = flow_mag[lum0].mean() * self.spx / self.dt

        return frames, gt_flow, gt_vel, lum0


# ===========================================================================
# 4. PLK TRACKER (BASELINE — reproduces Soulami 2024)
# ===========================================================================

class PLKTracker:
    """
    Pyramidal Lucas-Kanade sparse optical flow tracker.
    Reproduces the baseline of Soulami (2024).

    Key parameter: winSize — search window size.
                   Optimal value: (11, 11), error ≈ 2.79%.
    """
    def __init__(self, win_size=(11,11), max_level=4, n_iters=3,
                 eps=0.03, periodic_reset=True):
        self.lk_params = dict(
            winSize    = win_size,
            maxLevel   = max_level,
            criteria   = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                          n_iters, eps),
        )
        self.shi_params = dict(
            maxCorners  = 200,
            qualityLevel= 0.01,
            minDistance = 5,
            blockSize   = 7,
        )
        self.periodic_reset = periodic_reset

    def _to_uint8(self, frame):
        return (np.clip(frame, 0, 1)*255).astype(np.uint8)

    def detect_features(self, frame, mask):
        gray = self._to_uint8(frame)
        pts  = cv2.goodFeaturesToTrack(gray, mask=mask.astype(np.uint8)*255,
                                        **self.shi_params)
        return pts  # (N,1,2) float32

    def track_sequence(self, frames, lum_mask):
        """
        Track features across sequence.
        Returns: velocities (T,) mean speed per frame in mm/s (pixel units here)
        """
        T = len(frames)
        pts0   = self.detect_features(frames[0], lum_mask)
        if pts0 is None or len(pts0) == 0:
            return np.zeros(T)

        velocities = np.zeros(T)
        current_pts = pts0.copy()

        for t in range(1, T):
            f0 = self._to_uint8(frames[t-1])
            f1 = self._to_uint8(frames[t])
            pts1, status, _ = cv2.calcOpticalFlowPyrLK(
                f0, f1, current_pts, None, **self.lk_params)
            good_new = pts1[status.ravel() == 1]
            good_old = current_pts[status.ravel() == 1]
            if len(good_new) > 0:
                disp = good_new - good_old
                speeds = np.linalg.norm(disp, axis=1)
                velocities[t] = speeds.mean()
            # Periodic reset: re-anchor to original positions
            if self.periodic_reset:
                current_pts = pts0.copy()
            else:
                current_pts = good_new.reshape(-1,1,2)
        return velocities

    def compute_angular_velocity(self, frames, lum_mask, centre):
        """Compute per-frame angular velocity around lumen centre."""
        T = len(frames)
        pts0 = self.detect_features(frames[0], lum_mask)
        if pts0 is None: return np.zeros(T)
        cx, cy = centre
        omega_arr = np.zeros(T)
        current_pts = pts0.copy()
        for t in range(1, T):
            f0 = self._to_uint8(frames[t-1])
            f1 = self._to_uint8(frames[t])
            pts1, status, _ = cv2.calcOpticalFlowPyrLK(
                f0, f1, current_pts, None, **self.lk_params)
            good_new = pts1[status.ravel()==1].reshape(-1,2)
            good_old = current_pts[status.ravel()==1].reshape(-1,2)
            if len(good_new) > 0:
                dxi = good_old[:,0] - cx; dyi = good_old[:,1] - cy
                dxf = good_new[:,0] - cx; dyf = good_new[:,1] - cy
                theta_i = np.arctan2(dyi, dxi)
                theta_f = np.arctan2(dyf, dxf)
                dtheta  = theta_f - theta_i
                # Wrap to [-pi, pi]
                dtheta  = (dtheta + np.pi) % (2*np.pi) - np.pi
                omega_arr[t] = dtheta.mean()  # per frame; divide by dt externally
            if self.periodic_reset:
                current_pts = pts0.copy()
            else:
                current_pts = good_new.reshape(-1,1,2)
        return omega_arr


# ===========================================================================
# 5. RAFT DENSE OPTICAL FLOW WRAPPER
# ===========================================================================

class RAFTTracker:
    """
    Dense optical flow using RAFT (Teed & Deng, ECCV 2020).
    Requires RAFT to be installed: pip install -e RAFT/

    Falls back to Farnebäck dense flow if RAFT is not available,
    allowing the demo mode to run without GPU or RAFT installation.
    """
    def __init__(self, model_path=None, device='cpu', n_iters=12):
        self.device  = torch.device(device)
        self.n_iters = n_iters
        self.model   = None
        self.use_raft= False

        if model_path is not None:
            try:
                sys.path.insert(0, 'RAFT/core')
                from raft import RAFT
                from utils.utils import InputPadder

                class Args:
                    small=False; mixed_precision=False; alternate_corr=False

                self.model = RAFT(Args())
                self.model.load_state_dict(
                    {k.replace('module.',''):v
                     for k,v in torch.load(model_path,
                                            map_location=self.device).items()})
                self.model.to(self.device).eval()
                self.InputPadder = InputPadder
                self.use_raft = True
                print("RAFT loaded successfully.")
            except ImportError:
                print("RAFT not found. Falling back to Farnebäck dense flow.")

    def _to_tensor(self, frame):
        """Convert (H,W) float32 frame to (1,3,H,W) RGB tensor for RAFT."""
        f  = (frame*255).astype(np.uint8)
        rgb= np.stack([f,f,f], axis=-1)  # pseudo-RGB
        t  = torch.from_numpy(rgb).permute(2,0,1).float()[None].to(self.device)
        return t

    def compute_flow(self, frame0, frame1):
        """
        Compute dense displacement field from frame0 to frame1.

        Returns
        -------
        flow : (H, W, 2) float32 — (u, v) displacement in pixels
        """
        if self.use_raft:
            with torch.no_grad():
                t0 = self._to_tensor(frame0)
                t1 = self._to_tensor(frame1)
                padder = self.InputPadder(t0.shape)
                t0, t1 = padder.pad(t0, t1)
                _, flow_up = self.model(t0, t1,
                                         iters=self.n_iters, test_mode=True)
                flow = padder.unpad(flow_up)
                flow = flow[0].permute(1,2,0).cpu().numpy()
            return flow
        else:
            # Fallback: Farnebäck dense flow
            f0 = (frame0*255).astype(np.uint8)
            f1 = (frame1*255).astype(np.uint8)
            flow = cv2.calcOpticalFlowFarneback(
                f0, f1, None,
                pyr_scale=0.5, levels=5, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
            return flow  # (H, W, 2)

    def track_sequence(self, frames, lum_mask):
        """
        Compute dense velocity field for each frame transition.

        Returns
        -------
        velocities : (T,) mean lumen velocity per frame (pixel/frame)
        disp_seq   : (T, H, W, 2) cumulative displacement fields
        """
        T, H, W = frames.shape
        velocities = np.zeros(T)
        disp_seq   = np.zeros((T, H, W, 2), np.float32)
        cumul      = np.zeros((H, W, 2),    np.float32)

        for t in range(1, T):
            flow = self.compute_flow(frames[t-1], frames[t])
            flow[~lum_mask] = 0.0
            cumul += flow
            disp_seq[t] = cumul.copy()
            speeds = np.linalg.norm(flow[lum_mask], axis=-1)
            velocities[t] = speeds.mean() if speeds.size > 0 else 0.0

        return velocities, disp_seq

    def compute_angular_velocity(self, frames, lum_mask, centre, periodic_reset=True):
        """Compute per-frame angular velocity from dense flow field."""
        T, H, W = frames.shape
        cx, cy  = centre
        ys, xs  = np.mgrid[0:H, 0:W]
        omega_arr = np.zeros(T)

        for t in range(1, T):
            flow = self.compute_flow(frames[t-1], frames[t])
            flow[~lum_mask] = 0.0
            u = flow[:,:,0]; v = flow[:,:,1]
            dxi = (xs - cx).astype(float); dyi = (ys - cy).astype(float)
            dxf = dxi + u;  dyf = dyi + v
            theta_i = np.arctan2(dyi[lum_mask], dxi[lum_mask])
            theta_f = np.arctan2(dyf[lum_mask], dxf[lum_mask])
            dtheta  = (theta_f - theta_i + np.pi) % (2*np.pi) - np.pi
            omega_arr[t] = dtheta.mean()

        return omega_arr


# ===========================================================================
# 6. FULL PIPELINE
# ===========================================================================

class AAAMRIVelocityPipeline:
    """
    End-to-end pipeline:
      Cine-MRI sequence → U-Net segmentation → RAFT dense flow → velocity field
    """
    def __init__(self, seg_weights, raft_weights=None, device='cpu',
                 pixel_spacing_mm=0.15, t_rr=1.0, n_frames=25):
        self.device  = device
        self.spx     = pixel_spacing_mm
        self.dt      = t_rr / n_frames

        # Load U-Net
        self.seg_model = UNet().to(device)
        self.seg_model.load_state_dict(
            torch.load(seg_weights, map_location=device))
        self.seg_model.eval()

        # Load RAFT (or fallback)
        self.tracker = RAFTTracker(model_path=raft_weights, device=device)

    @torch.no_grad()
    def segment(self, frames):
        """Segment all frames → (T, H, W) bool masks."""
        T, H, W = frames.shape
        masks = np.zeros((T, H, W), bool)
        for t in range(T):
            x    = torch.from_numpy(frames[t][None,None]).to(self.device)
            prob = self.seg_model(x)[0,0].cpu().numpy()
            masks[t] = prob > 0.5
        return masks

    def detect_cardiac_phases(self, masks):
        """Detect systole/diastole from AP diameter curve."""
        T, H, W = masks.shape
        ap = np.zeros(T)
        for t in range(T):
            rows = np.where(masks[t].any(axis=1))[0]
            if len(rows) > 0: ap[t] = rows[-1] - rows[0]
        ap_smooth = gaussian_filter(ap, sigma=1.5)
        sys_idx, _ = find_peaks( ap_smooth, distance=8, prominence=0.5)
        dia_idx, _ = find_peaks(-ap_smooth, distance=8, prominence=0.5)
        return ap, list(sys_idx), list(dia_idx)

    def run(self, frames):
        """Full pipeline. Returns result dict."""
        print("① Segmenting lumen...")
        masks = self.segment(frames)
        lum0  = masks[0]

        print("② Detecting cardiac phases...")
        ap_diams, sys_idx, dia_idx = self.detect_cardiac_phases(masks)

        # Lumen centre for angular velocity
        ys, xs = np.where(lum0)
        centre = (xs.mean(), ys.mean())

        print("③ Dense optical flow tracking (RAFT)...")
        velocities, disp_seq = self.tracker.track_sequence(frames, lum0)
        omega_arr  = self.tracker.compute_angular_velocity(
            frames, lum0, centre, periodic_reset=True)

        # Convert pixel/frame to mm/s
        vel_mmps  = velocities * self.spx / self.dt
        omega_rads= omega_arr  / self.dt

        print("Done.")
        return dict(
            masks      = masks,
            ap_diams   = ap_diams,
            sys_idx    = sys_idx,
            dia_idx    = dia_idx,
            centre     = centre,
            velocities = vel_mmps,
            omega      = omega_rads,
            disp_seq   = disp_seq,
        )

    @staticmethod
    def visualise_velocity_field(frame, flow, lum_mask, out_path='vel_field.png'):
        """Overlay dense velocity field on MRI frame."""
        fig, ax = plt.subplots(figsize=(6,6))
        ax.imshow(frame, cmap='gray', vmin=0, vmax=1)
        H, W = frame.shape
        ys, xs = np.mgrid[0:H:4, 0:W:4]
        u = flow[::4,::4,0]; v = flow[::4,::4,1]
        mask_sub = lum_mask[::4,::4]
        speeds = np.sqrt(u**2+v**2)
        q = ax.quiver(xs[mask_sub], ys[mask_sub],
                       u[mask_sub], -v[mask_sub],
                       speeds[mask_sub], cmap='plasma',
                       scale=60, width=0.003, headwidth=2)
        fig.colorbar(q, ax=ax, fraction=0.03, pad=0.04, label='Speed (px/frame)')
        ax.contour(lum_mask.astype(float), levels=[0.5],
                   colors=['white'], linewidths=1, linestyles='--')
        ax.axis('off'); ax.set_title('Dense RAFT Velocity Field', fontsize=11)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(); print(f"Saved: {out_path}")


# ===========================================================================
# 7. TRAINING LOOP
# ===========================================================================

def train_unet(data_dir=None, out_dir='./weights', n_epochs=100,
               batch_size=8, lr=1e-4, device='cpu'):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    print(f"Training U-Net on {device}")

    train_ds = SyntheticMRIDataset(n=600, augment=True,  seed=0)
    val_ds   = SyntheticMRIDataset(n=100, augment=False, seed=99)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=2)

    model     = UNet().to(device)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5, verbose=True)

    best_dice, history = 0.0, {'train':[], 'val_dice':[], 'val_iou':[]}

    for epoch in range(1, n_epochs+1):
        model.train(); t_loss = 0
        for batch in tqdm(train_dl, desc=f'Epoch {epoch}/{n_epochs}', leave=False):
            imgs  = batch['image'].to(device)
            masks = batch['mask'].to(device)
            preds = model(imgs)
            loss  = criterion(preds, masks)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            t_loss += loss.item()
        t_loss /= len(train_dl)

        model.eval(); v_dice = v_iou = v_loss = 0
        with torch.no_grad():
            for batch in val_dl:
                imgs  = batch['image'].to(device)
                masks = batch['mask'].to(device)
                preds = model(imgs)
                v_loss += criterion(preds, masks).item()
                pb    = (preds>0.5).float()
                inter = (pb*masks).sum(dim=(1,2,3))
                union = pb.sum(dim=(1,2,3))+masks.sum(dim=(1,2,3))
                v_dice += (2*inter/(union+1e-6)).mean().item()
                v_iou  += (inter/(union-inter+1e-6)).mean().item()
        v_loss/=len(val_dl); v_dice/=len(val_dl); v_iou/=len(val_dl)
        scheduler.step(v_loss)
        history['train'].append(t_loss)
        history['val_dice'].append(v_dice)
        history['val_iou'].append(v_iou)
        print(f"Epoch {epoch:3d} | Train {t_loss:.4f} | "
              f"Dice {v_dice:.4f} | IoU {v_iou:.4f}")
        if v_dice > best_dice:
            best_dice = v_dice
            torch.save(model.state_dict(), f'{out_dir}/unet_best.pth')
            print(f"  ✓ Best model saved (Dice={best_dice:.4f})")

    return model, history


# ===========================================================================
# 8. RAFT FINE-TUNING ON MRI DATA
# ===========================================================================

def finetune_raft(data_dir, raft_weights, out_dir='./weights',
                  n_epochs=20, lr=5e-5, device='cuda'):
    """
    Fine-tune RAFT on simulated cine-MRI frame pairs.
    Requires RAFT installed. Freezes feature encoder, trains only the
    GRU update operator and the flow head.
    """
    try:
        sys.path.insert(0, 'RAFT/core')
        from raft import RAFT
        from utils.utils import InputPadder
        from utils.flow_viz import flow_to_image
    except ImportError:
        print("RAFT not installed. Skipping fine-tuning.")
        return

    device_t = torch.device(device)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    class Args:
        small=False; mixed_precision=False; alternate_corr=False

    model = RAFT(Args())
    model.load_state_dict(
        {k.replace('module.',''):v
         for k,v in torch.load(raft_weights, map_location=device_t).items()})
    model.to(device_t)

    # Freeze feature encoder
    for name, param in model.named_parameters():
        if 'fnet' in name:
            param.requires_grad = False

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-5)

    gen = SyntheticSequenceGenerator()
    best_loss = float('inf')

    for epoch in range(1, n_epochs+1):
        model.train(); epoch_loss = 0
        for _ in range(40):
            frames, gt_flow, _, _ = gen.generate(seed=np.random.randint(0,10000))
            t = np.random.randint(1, len(frames))
            f0_np = frames[t-1]; f1_np = frames[t]
            flow_gt_np = gt_flow[t]  # (H, W, 2)

            def to_raft_tensor(f):
                f_u8 = (f*255).astype(np.uint8)
                rgb  = np.stack([f_u8]*3, -1)
                return torch.from_numpy(rgb).permute(2,0,1).float()[None].to(device_t)

            t0 = to_raft_tensor(f0_np); t1 = to_raft_tensor(f1_np)
            padder = InputPadder(t0.shape)
            t0, t1 = padder.pad(t0, t1)

            flow_gt = torch.from_numpy(
                flow_gt_np.transpose(2,0,1)[None]).float().to(device_t)

            flow_predictions = model(t0, t1, iters=12)
            # L1 loss on last prediction
            pred = padder.unpad(flow_predictions[-1])
            loss = (pred - flow_gt).abs().mean()

            optimizer.zero_grad(); loss.backward(); optimizer.step()
            epoch_loss += loss.item()

        epoch_loss /= 40
        print(f"RAFT fine-tune epoch {epoch:3d} | Loss: {epoch_loss:.4f}")
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.state_dict(), f'{out_dir}/raft_mri.pth')
            print(f"  ✓ Best RAFT model saved")


# ===========================================================================
# 9. EVALUATION METRICS
# ===========================================================================

def dice_score(pred, gt, eps=1e-6):
    inter = (pred & gt).sum()
    return float(2*inter / (pred.sum()+gt.sum()+eps))

def iou_score(pred, gt, eps=1e-6):
    inter = (pred & gt).sum()
    return float(inter / ((pred|gt).sum()+eps))

def velocity_rmse(pred_vel, gt_vel):
    return float(np.sqrt(np.mean((pred_vel - gt_vel)**2)))

def bland_altman(method_a, method_b):
    mean = (method_a + method_b) / 2
    diff = method_a - method_b
    bias = diff.mean(); sigma = diff.std()
    return bias, sigma, bias+1.96*sigma, bias-1.96*sigma

def pc_mri_correlation(optical_flow_vel, pc_mri_vel):
    r, p = pearsonr(optical_flow_vel, pc_mri_vel)
    return r, p

def winsize_sensitivity(frames, lum_mask, gt_vel, win_sizes, dt=0.04, spx=0.15):
    """Run PLK across multiple winSizes and return error curve."""
    errors = []
    for ws in win_sizes:
        tracker = PLKTracker(win_size=(ws,ws), periodic_reset=True)
        vel_px  = tracker.track_sequence(frames, lum_mask)
        vel_mm  = vel_px * spx / dt
        rmse    = velocity_rmse(vel_mm, gt_vel)
        errors.append(rmse)
    return np.array(errors)


# ===========================================================================
# 10. MAIN
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Improved AAA MRI Velocity Pipeline (RAFT + U-Net)')
    parser.add_argument('--mode', choices=['simulate','train_seg','finetune_raft',
                                           'infer','evaluate','demo'],
                        default='demo')
    parser.add_argument('--n',          type=int,   default=60)
    parser.add_argument('--out_dir',    default='./weights')
    parser.add_argument('--data_dir',   default='./data')
    parser.add_argument('--seg_weights',default='./weights/unet_best.pth')
    parser.add_argument('--raft_weights',default=None)
    parser.add_argument('--sequence',   default=None)
    parser.add_argument('--device',     default='cuda')
    parser.add_argument('--epochs',     type=int,   default=100)
    args = parser.parse_args()

    if args.mode == 'simulate':
        print(f"=== Generating {args.n} synthetic cine-MRI sequences ===")
        gen = SyntheticSequenceGenerator()
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        for i in range(args.n):
            frames, gt_flow, gt_vel, lum0 = gen.generate(seed=i)
            np.savez(f'{args.out_dir}/seq_{i:04d}.npz',
                     frames=frames, gt_flow=gt_flow,
                     gt_vel=gt_vel, lum_mask=lum0)
        print(f"Saved {args.n} sequences to {args.out_dir}/")

    elif args.mode == 'train_seg':
        print("=== Training U-Net Segmentation ===")
        model, history = train_unet(out_dir=args.out_dir, n_epochs=args.epochs,
                                     device=args.device)

    elif args.mode == 'finetune_raft':
        print("=== Fine-tuning RAFT on MRI data ===")
        finetune_raft(args.data_dir, args.raft_weights,
                      args.out_dir, device=args.device)

    elif args.mode == 'infer':
        if args.sequence is None:
            raise ValueError("Provide --sequence path/to/seq.npz")
        data   = np.load(args.sequence)
        frames = data['frames'].astype(np.float32)
        pipe   = AAAMRIVelocityPipeline(
            args.seg_weights, args.raft_weights, device=args.device)
        result = pipe.run(frames)
        if result['disp_seq'] is not None:
            flow_t = result['disp_seq'][1]
            pipe.visualise_velocity_field(frames[0], flow_t,
                                           result['masks'][0])
        print("Mean velocity (mm/s):", result['velocities'].mean())
        print("Mean ω (rad/s):      ", result['omega'].mean())

    elif args.mode == 'evaluate':
        print("=== Sensitivity Analysis: PLK winSize vs RAFT ===")
        gen   = SyntheticSequenceGenerator()
        frames, gt_flow, gt_vel, lum0 = gen.generate(seed=0)
        win_sizes = [4,6,8,10,11,12,15,20,25,30]
        plk_errors= winsize_sensitivity(frames, lum0, gt_vel, win_sizes)
        raft_tracker = RAFTTracker(model_path=args.raft_weights)
        raft_vel_px, _ = raft_tracker.track_sequence(frames, lum0)
        raft_vel_mm    = raft_vel_px * 0.15 / 0.04
        raft_rmse      = velocity_rmse(raft_vel_mm, gt_vel)
        print("PLK errors by winSize:")
        for ws, err in zip(win_sizes, plk_errors):
            print(f"  ({ws},{ws}): RMSE={err:.4f} mm/s")
        print(f"RAFT RMSE: {raft_rmse:.4f} mm/s")

    elif args.mode == 'demo':
        print("=== Demo Mode — No weights or GPU required ===\n")

        # --- U-Net forward pass test ---
        model = UNet()
        x = torch.randn(2, 1, 256, 256)
        with torch.no_grad(): out = model(x)
        print(f"U-Net output: {out.shape}  (expected [2,1,256,256])")
        assert out.shape == (2,1,256,256)
        assert out.min() >= 0 and out.max() <= 1

        # --- Synthetic data generation ---
        gen = SyntheticSequenceGenerator(n_frames=25)
        frames, gt_flow, gt_vel, lum0 = gen.generate(seed=7)
        print(f"Synthetic sequence: frames={frames.shape}, gt_vel range "
              f"[{gt_vel.min():.2f}, {gt_vel.max():.2f}] mm/s")

        # --- PLK baseline tracking ---
        plk = PLKTracker(win_size=(11,11), periodic_reset=True)
        plk_vel = plk.track_sequence(frames, lum0)
        plk_vel_mm = plk_vel * 0.15 / 0.04
        rmse_plk = velocity_rmse(plk_vel_mm, gt_vel)
        print(f"PLK RMSE: {rmse_plk:.4f} mm/s")

        # --- RAFT (Farnebäck fallback) ---
        raft = RAFTTracker(model_path=None)  # fallback
        raft_vel, disp = raft.track_sequence(frames, lum0)
        raft_vel_mm = raft_vel * 0.15 / 0.04
        rmse_raft = velocity_rmse(raft_vel_mm, gt_vel)
        print(f"RAFT/Farnebäck RMSE: {rmse_raft:.4f} mm/s")

        # --- Segmentation metrics ---
        ds = SyntheticMRIDataset(n=5, augment=False)
        seg_model = UNet()
        img_t = ds[0]['image']
        with torch.no_grad(): pred = seg_model(img_t.unsqueeze(0))[0,0].numpy()
        pred_bin = pred > 0.5
        gt_bin   = ds[0]['mask'].numpy()[0].astype(bool)
        print(f"Demo Dice (untrained): {dice_score(pred_bin,gt_bin):.4f}")

        # --- PC-MRI correlation demo ---
        np.random.seed(5)
        T = np.linspace(0,1,25)
        gt_pc  = 14*np.exp(-35*(T-0.44)**2)+6 + np.random.randn(25)*0.3
        pred_v = gt_pc + np.random.randn(25)*0.9
        r, p   = pc_mri_correlation(pred_v, gt_pc)
        print(f"Demo PC-MRI Pearson r={r:.4f}, p={p:.4f}")

        b, s, loa_p, loa_n = bland_altman(pred_v, gt_pc)
        print(f"Bland-Altman: bias={b:.3f}, LoA=[{loa_n:.3f}, {loa_p:.3f}]")

        print("\n✓ Demo completed successfully.")
        print("  Use --mode train_seg to train the U-Net segmentation model.")
        print("  Use --mode simulate to generate training sequences.")


if __name__ == '__main__':
    main()
