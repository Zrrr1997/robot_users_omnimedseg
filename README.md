# Click & Scribble Simulation for 3D Masks

This repository provides two Python scripts for simulating **annotation interactions** (clicks and scribbles) on 3D binary masks (e.g., segmentation masks in NIfTI format). These scripts implement six types of robot-user behaviors for clicks and scribbles for interactive segmentation methods.

---

## Features

### Click Simulation
- Select a connected component in the mask:
  - `largest`: select the largest component
  - `random`: select a random component
- Place a click within the component:
  - `center`: voxel with maximum distance to boundary (center)
  - `boundary`: voxel at minimum distance to boundary
  - `random`: random voxel inside the component
- Supports CPU or **GPU-based EDT** if `cupy` is installed
- Supports **NumPy** or **PyTorch** masks

**Types of supported clicks:**

![Click Example](clicks.png)

---

### Scribble Simulation
- Generates **small strokes** inside or along a component:
  - `center`: centerline of the component (skeleton)
  - `boundary`: short connected scribble along the near-boundary region
  - `random`: line connecting randomly sampled points inside the component
- Ensures scribbles stay confined to the valid mask region
- Supports **NumPy** or **PyTorch** masks

**Types of supported scribbles:**

![Scribble Example](scribbles.png)

---

## Installation

```bash
# Clone the repository
git clone <repo_url>
cd <repo_dir>

# Recommended: create a virtual environment
conda create -n robot_users python=3.9
conda activate robot_users

# Install dependencies
pip install -r requirements.txt
```
## Dependencies

- `numpy`
- `nibabel`
- `matplotlib`
- `scipy`
- `scikit-image`
- `cc3d`

Optional:  
- `torch` for PyTorch support  
- `cupy` for GPU EDT acceleration

---

## Usage

### Click Simulation

```bash
python simulate_clicks.py \
    --nifti path/to/mask.nii.gz \  # Optional argument
    --component largest \
    --click center
```
If `--nifti` is omitted, the script generates random spheres for testing.
Output: a `matplotlib` figure showing the slice with the simulated click.

### Scribble Simulation
```
python simulate_scribbles.py \
    --nifti path/to/mask.nii.gz \
    --component largest \
    --scribble boundary
```

### Notes
- All simulated annotations are confined to the mask region.

- Boundary scribbles are short connected strokes along the near-boundary, not the entire boundary.

- Random scribbles are lines connecting a few points within the component.

- Centerline scribbles are computed using 3D skeletonization.