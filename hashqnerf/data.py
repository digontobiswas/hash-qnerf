"""NeRF synthetic (Blender) dataset loader.

Directory layout expected:
    <root>/<scene>/transforms_train.json
    <root>/<scene>/transforms_val.json
    <root>/<scene>/transforms_test.json
    <root>/<scene>/train/r_0.png ...
"""
import json
import os

import numpy as np
import torch
from PIL import Image

# Standard bounds for the Blender synthetic scenes.
NEAR, FAR, AABB = 2.0, 6.0, 1.5


class BlenderScene:
    def __init__(self, root, scene, split, resolution=200, white_background=True,
                 max_images=None):
        self.split = split
        self.white_background = white_background
        meta_path = os.path.join(root, scene, f"transforms_{split}.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"{meta_path} not found. Download nerf_synthetic and unzip it so "
                f"that {os.path.join(root, scene)} exists."
            )
        with open(meta_path) as f:
            meta = json.load(f)

        frames = meta["frames"]
        if max_images is not None:
            # Deterministic, evenly spaced subset -- the SAME indices for every
            # model, which is what makes a subsampled test split comparable.
            idx = np.linspace(0, len(frames) - 1, max_images).round().astype(int)
            frames = [frames[i] for i in idx]
            self.frame_indices = idx.tolist()
        else:
            self.frame_indices = list(range(len(frames)))

        imgs, poses = [], []
        for fr in frames:
            p = os.path.join(root, scene, fr["file_path"].lstrip("./") + ".png")
            img = Image.open(p).convert("RGBA").resize(
                (resolution, resolution), Image.LANCZOS)
            a = np.asarray(img, dtype=np.float32) / 255.0      # (H,W,4)
            rgb, alpha = a[..., :3], a[..., 3:]
            # White-background compositing: the Blender synthetic convention.
            imgs.append(rgb * alpha + (1.0 - alpha) if white_background else rgb * alpha)
            poses.append(np.array(fr["transform_matrix"], dtype=np.float32))

        self.images = torch.from_numpy(np.stack(imgs))          # (N,H,W,3)
        self.poses = torch.from_numpy(np.stack(poses))          # (N,4,4)
        self.H = self.W = resolution
        self.focal = 0.5 * self.W / np.tan(0.5 * float(meta["camera_angle_x"]))

    def __len__(self):
        return self.images.shape[0]

    def rays_for_image(self, i):
        return get_rays(self.H, self.W, self.focal, self.poses[i])

    def all_rays(self):
        """Flattened rays + colours over every image. Used for training."""
        os_, ds_ = [], []
        for i in range(len(self)):
            o, d = self.rays_for_image(i)
            os_.append(o.reshape(-1, 3))
            ds_.append(d.reshape(-1, 3))
        return (torch.cat(os_), torch.cat(ds_),
                self.images.reshape(-1, 3))


def get_rays(H, W, focal, c2w):
    """Pinhole camera, OpenGL convention (NeRF's). -> origins, dirs (H,W,3)."""
    j, i = torch.meshgrid(
        torch.arange(H, dtype=torch.float32),
        torch.arange(W, dtype=torch.float32),
        indexing="ij",
    )
    dirs = torch.stack([(i - W * 0.5) / focal,
                        -(j - H * 0.5) / focal,
                        -torch.ones_like(i)], dim=-1)           # (H,W,3)
    rays_d = (dirs[..., None, :] * c2w[:3, :3]).sum(-1)
    rays_o = c2w[:3, 3].expand(rays_d.shape)
    return rays_o, rays_d
