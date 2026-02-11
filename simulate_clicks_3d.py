#!/usr/bin/env python3

import argparse
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import cc3d

from scipy.ndimage import distance_transform_edt as scipy_edt


# ------------------------------------------------------------
# Optional Torch Support
# ------------------------------------------------------------
try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


# ============================================================
# Conversion Utilities
# ============================================================
class ArrayUtils:

    @staticmethod
    def to_numpy(mask):
        """Accept numpy or torch tensor → numpy bool array"""

        if TORCH_AVAILABLE and isinstance(mask, torch.Tensor):
            return mask.detach().cpu().numpy().astype(bool)

        return np.asarray(mask).astype(bool)

    @staticmethod
    def is_torch(mask):
        return TORCH_AVAILABLE and isinstance(mask, torch.Tensor)


# ============================================================
# EDT Backend
# ============================================================
class EDTBackend:

    def __init__(self):
        self.cupy_available = False
        self.cp = None
        self.gpu_edt = None

        try:
            import cupy as cp
            from cupyx.scipy.ndimage import distance_transform_edt as cupy_edt

            _ = cp.cuda.runtime.getDeviceCount()

            self.cupy_available = True
            self.cp = cp
            self.gpu_edt = cupy_edt

        except Exception:
            self.cupy_available = False

    def compute(self, mask):

        mask_np = ArrayUtils.to_numpy(mask)

        if self.cupy_available:
            try:
                mask_gpu = self.cp.asarray(mask_np)
                edt_gpu = self.gpu_edt(mask_gpu)
                return self.cp.asnumpy(edt_gpu)
            except Exception:
                return scipy_edt(mask_np)

        return scipy_edt(mask_np)

    def info(self):
        return "GPU (CuPy)" if self.cupy_available else "CPU (SciPy)"


# ============================================================
# Component Selector
# ============================================================
class ComponentSelector:

    def __init__(self, connectivity=26):
        self.connectivity = connectivity

    def select(self, mask, strategy):

        mask_np = ArrayUtils.to_numpy(mask)

        labels = cc3d.connected_components(mask_np, connectivity=self.connectivity)
        stats = cc3d.statistics(labels)

        voxel_counts = stats["voxel_counts"]

        if len(voxel_counts) <= 1:
            raise ValueError("No connected components found.")

        component_ids = np.arange(1, len(voxel_counts))

        if strategy == "largest":
            cid = component_ids[np.argmax(voxel_counts[1:])]
        elif strategy == "random":
            cid = np.random.choice(component_ids)
        else:
            raise ValueError("Invalid component strategy")

        component_np = labels == cid

        # ---- Return in same type as input ----
        if ArrayUtils.is_torch(mask):
            return torch.from_numpy(component_np).to(mask.device)

        return component_np


# ============================================================
# Click Placement
# ============================================================
class ClickPlacer:

    def __init__(self, edt_backend: EDTBackend):
        self.edt_backend = edt_backend

    def place(self, component_mask, strategy):

        component_np = ArrayUtils.to_numpy(component_mask)

        coords = np.argwhere(component_np)

        if len(coords) == 0:
            raise ValueError("Component empty")

        if strategy == "random":
            return tuple(coords[np.random.randint(len(coords))])

        edt = self.edt_backend.compute(component_np)

        if strategy == "center":
            idx = np.argmax(edt)

        elif strategy == "boundary":
            edt_masked = np.where(component_np, edt, np.inf)
            idx = np.argmin(edt_masked)

        else:
            raise ValueError("Invalid click strategy")

        return np.unravel_index(idx, edt.shape)


# ============================================================
# Simulator
# ============================================================
class ClickSimulator:

    def __init__(self, component_selector, click_placer):
        self.component_selector = component_selector
        self.click_placer = click_placer

    def simulate(self, mask, comp_strategy, click_strategy):

        component = self.component_selector.select(mask, comp_strategy)
        click = self.click_placer.place(component, click_strategy)

        return click


# ============================================================
# Volume Utilities
# ============================================================
class VolumeUtils:

    @staticmethod
    def load_nifti(path, as_torch=False):

        nii = nib.load(path)
        mask = nii.get_fdata() > 0

        if as_torch and TORCH_AVAILABLE:
            return torch.from_numpy(mask)

        return mask

    @staticmethod
    def generate_random_spheres(shape=(128, 128, 64), n_spheres=5, as_torch=False):

        vol = np.zeros(shape, dtype=np.uint8)
        grid = np.indices(shape).transpose(1, 2, 3, 0)

        for _ in range(n_spheres):

            center = np.array([
                np.random.randint(20, shape[0] - 20),
                np.random.randint(20, shape[1] - 20),
                np.random.randint(10, shape[2] - 10),
            ])

            radius = np.random.randint(8, 20)
            dist = np.linalg.norm(grid - center, axis=-1)

            vol |= dist <= radius

        vol = vol.astype(bool)

        if as_torch and TORCH_AVAILABLE:
            return torch.from_numpy(vol)

        return vol

    @staticmethod
    def visualize_slice(mask, click):

        mask_np = ArrayUtils.to_numpy(mask)

        z = click[2]
        slice_mask = mask_np[:, :, z].astype(np.uint8) * 255

        plt.figure(figsize=(6, 6))
        plt.imshow(slice_mask, cmap="gray")
        plt.scatter(click[1], click[0], c="red", s=60)
        plt.title(f"Slice {z} with simulated click")
        plt.axis("off")
        plt.show()


# ============================================================
# Argparse
# ============================================================
def parse_args():

    parser = argparse.ArgumentParser()

    parser.add_argument("--nifti", type=str, default=None)
    parser.add_argument("--torch", action="store_true")

    parser.add_argument(
        "--component",
        choices=["largest", "random"],
        default="largest"
    )

    parser.add_argument(
        "--click",
        choices=["center", "boundary", "random"],
        default="center"
    )

    return parser.parse_args()


# ============================================================
# Main - Sanity Check with a binary nifti or random spheres if no nifti is provided
# ============================================================
def main():

    args = parse_args()

    edt_backend = EDTBackend()
    selector = ComponentSelector()
    placer = ClickPlacer(edt_backend)
    simulator = ClickSimulator(selector, placer)

    print("EDT backend:", edt_backend.info())

    # ---- Load or generate volume ----
    if args.nifti:
        mask = VolumeUtils.load_nifti(args.nifti, as_torch=args.torch)
    else:
        print("Generating random spheres")
        mask = VolumeUtils.generate_random_spheres(as_torch=args.torch)

    click = simulator.simulate(
        mask,
        comp_strategy=args.component,
        click_strategy=args.click
    )

    print("Click voxel:", [int(el) for el in click])

    VolumeUtils.visualize_slice(mask, click)


if __name__ == "__main__":
    main()
