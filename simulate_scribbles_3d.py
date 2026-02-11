#!/usr/bin/env python3

import argparse
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import cc3d

from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize_3d


# ------------------------------------------------------------
# Optional Torch Support
# ------------------------------------------------------------
try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    TORCH_AVAILABLE = False


# ============================================================
# Array Utilities
# ============================================================
class ArrayUtils:

    @staticmethod
    def to_numpy(mask):
        if TORCH_AVAILABLE and isinstance(mask, torch.Tensor):
            return mask.detach().cpu().numpy().astype(bool)
        return np.asarray(mask).astype(bool)

    @staticmethod
    def is_torch(mask):
        return TORCH_AVAILABLE and isinstance(mask, torch.Tensor)

    @staticmethod
    def to_original_type(arr, ref):
        if ArrayUtils.is_torch(ref):
            return torch.from_numpy(arr).to(ref.device)
        return arr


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
        component_ids = np.arange(1, len(voxel_counts))

        if len(component_ids) == 0:
            raise ValueError("No connected components found.")

        if strategy == "largest":
            cid = component_ids[np.argmax(voxel_counts[1:])]
        elif strategy == "random":
            cid = np.random.choice(component_ids)
        else:
            raise ValueError("Invalid component strategy")

        component = labels == cid
        return ArrayUtils.to_original_type(component, mask)


# ============================================================
# Scribble Generator
# ============================================================
class ScribbleGenerator:

    # ---------- Centerline Scribble ----------
    def centerline(self, component):
        return skeletonize_3d(component)

    # ---------- Boundary Scribble (small non-zero boundary stroke) ----------
    def boundary(self, component, max_distance=2):
        """
        Small scribble along the boundary but slightly inside the object (non-zero EDT).
        max_distance: maximum EDT value to consider for the boundary scribble
        """
        comp_np = ArrayUtils.to_numpy(component)

        # Compute EDT inside the component
        edt = distance_transform_edt(comp_np)

        # Select voxels slightly inside the boundary (non-zero, but small EDT)
        boundary_voxels = (edt > 0) & (edt <= max_distance)
        coords = np.argwhere(boundary_voxels)

        if len(coords) < 2:
            # Not enough voxels, fallback to full component
            return comp_np

        # Pick two random boundary-near points
        p0, p1 = coords[np.random.choice(len(coords), 2, replace=False)]

        # Draw a line connecting them
        scribble = np.zeros_like(comp_np, dtype=bool)
        self._draw_line(scribble, p0, p1)

        # Restrict to selected boundary-near voxels
        scribble &= boundary_voxels

        return ArrayUtils.to_original_type(scribble, component)



    # ---------- Random Scribble ----------
    def random(self, component):

        coords = np.argwhere(component)

        n_pts = np.random.randint(3, 8)
        pts = coords[np.random.choice(len(coords), n_pts)]

        scribble = np.zeros_like(component, dtype=bool)

        for i in range(len(pts) - 1):
            self._draw_line(scribble, pts[i], pts[i + 1])

        scribble &= component
        return scribble

    # ---------- 3D Line Drawing ----------
    def _draw_line(self, vol, p0, p1):

        p0 = np.array(p0)
        p1 = np.array(p1)

        steps = int(np.linalg.norm(p1 - p0)) + 1

        for t in np.linspace(0, 1, steps):
            p = np.round(p0 * (1 - t) + p1 * t).astype(int)
            vol[tuple(p)] = True

    # ---------- Public Interface ----------
    def generate(self, component, strategy):

        comp_np = ArrayUtils.to_numpy(component)

        if strategy == "center":
            scribble = self.centerline(comp_np)
        elif strategy == "boundary":
            scribble = self.boundary(comp_np)
        elif strategy == "random":
            scribble = self.random(comp_np)
        else:
            raise ValueError("Invalid scribble strategy")

        return ArrayUtils.to_original_type(scribble, component)


# ============================================================
# Scribble Simulator
# ============================================================
class ScribbleSimulator:

    def __init__(self, selector, generator):
        self.selector = selector
        self.generator = generator

    def simulate(self, mask, comp_strategy, scribble_strategy):

        component = self.selector.select(mask, comp_strategy)
        scribble = self.generator.generate(component, scribble_strategy)

        return scribble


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

        vol = np.zeros(shape, dtype=bool)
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

        if as_torch and TORCH_AVAILABLE:
            return torch.from_numpy(vol)

        return vol

    @staticmethod
    def visualize(mask, scribble):

        mask_np = ArrayUtils.to_numpy(mask)
        scribble_np = ArrayUtils.to_numpy(scribble)

        # Pick slice with most scribble pixels
        z = np.argmax(scribble_np.sum(axis=(0, 1)))

        plt.figure(figsize=(6, 6))
        plt.imshow(mask_np[:, :, z].astype(np.uint8) * 255, cmap="gray")

        ys, xs = np.where(scribble_np[:, :, z])
        plt.scatter(xs, ys, c="red", s=5)

        plt.title("Simulated Scribble")
        plt.axis("off")
        plt.show()


# ============================================================
# Argparse
# ============================================================
def parse_args():

    parser = argparse.ArgumentParser(
        description="Scribble simulation with small connected boundary segment"
    )

    parser.add_argument("--nifti", type=str, default=None)
    parser.add_argument("--torch", action="store_true")

    parser.add_argument(
        "--component",
        choices=["largest", "random"],
        default="largest"
    )

    parser.add_argument(
        "--scribble",
        choices=["center", "boundary", "random"],
        default="center"
    )

    return parser.parse_args()


# ============================================================
# Main
# ============================================================
def main():

    args = parse_args()

    selector = ComponentSelector()
    generator = ScribbleGenerator()
    simulator = ScribbleSimulator(selector, generator)

    # ---- Load or generate mask ----
    if args.nifti:
        mask = VolumeUtils.load_nifti(args.nifti, as_torch=args.torch)
    else:
        print("Generating random spheres")
        mask = VolumeUtils.generate_random_spheres(as_torch=args.torch)

    scribble = simulator.simulate(
        mask,
        comp_strategy=args.component,
        scribble_strategy=args.scribble
    )

    VolumeUtils.visualize(mask, scribble)


if __name__ == "__main__":
    main()
