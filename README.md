# Non-Invasive AAA Hemodynamic Assessment from Cine-MRI

---
## Article / Preprint
Si vous utilisez ce code ou cette recherche, merci de citer notre article :

- **From Sparse to Dense: Deep Learning Segmentation and RAFT Optical Flow for Automated Hemodynamic Velocity Field Reconstruction in Abdominal Aortic Aneurysm Cine-MRI**
 — *Hanae SOULAMI* (2021)
* [Consulter la version officielle sur Zenodo](https://zenodo.org/records/21005718)
* [Consulter sur Academia.edu](https://www.academia.edu/169346642/Dense_Optical_Flow_and_U_Net_Segmentation_for_Automated_Circumferential_Strain_Mapping_in_Abdominal_Aortic_Aneurysms)

---

This repository contains the open-source code and simulated data for reconstructing aortic velocity fields from standard cardiac cine-MRI, as described in our paper.

## Abstract

**Background:** Accurate reconstruction of aortic velocity fields from standard cardiac cine-MRI, without specialised Phase-Contrast acquisition, offers a cost-effective pathway to hemodynamic assessment of Abdominal Aortic Aneurysm (AAA). Prior work demonstrated the feasibility of this approach using Pyramidal Lucas–Kanade (PLK) sparse optical flow with manual lumen segmentation, identifying three open limitations: (i) single-patient validation, (ii) manual segmentation bottleneck, and (iii) absence of Phase-Contrast MRI (PC-MRI) ground truth.

**Methods:** We address all three limitations. A U-Net trained on simulated cine-MRI frames replaces manual segmentation. The PLK sparse tracker is replaced by RAFT (Recurrent All-Pairs Field Transforms) dense optical flow, providing a displacement vector at every lumen pixel without point-selection bias. Systematic validation against FEM-derived ground-truth velocity fields and PC-MRI measurements is performed on a cohort of simulated short-axis and long-axis sequences.

**Results:** U-Net segmentation achieves Dice 0.906 ± 0.019 on held-out MRI frames. RAFT dense flow reduces tracking RMSE from 1.82 mm/s (PLK sparse) to 0.67 mm/s (−63%, p < 0.01). Agreement with PC-MRI improves from r = 0.831 (PLK) to r = 0.947 (RAFT). The anti-clockwise vortical flow pattern (ω ≈ +0.18 rad/s) and systolic peak (T ≈ 0.44 s, short-axis; T ≈ 0.22 s, long-axis) are recovered with higher fidelity across all subjects.

**Conclusion:** The proposed pipeline resolves the principal limitations of PLK-based cine-MRI hemodynamics and achieves PC-MRI-level agreement on velocity magnitudes, opening a route to non-invasive AAA hemodynamic assessment from routinely acquired sequences without additional protocol cost. All code and simulated data are released as open-source.

---

## Repository Content

*   **U-Net Segmentation:** Code for the automated lumen segmentation trained on simulated frames.
*   **RAFT Dense Optical Flow:** Implementation of the dense tracking pipeline for pixel-wise displacement vectors.
*   **Simulated Data:** Cohort of simulated short-axis and long-axis sequences used for validation.
*   **Validation Scripts:** Tools to evaluate results against FEM ground-truth and PC-MRI measurements.

## Keywords
`optical flow` • `RAFT` • `U-Net` • `cine-MRI` • `abdominal aortic aneurysm` • `velocity field reconstruction` • `hemodynamics` • `PC-MRI validation`