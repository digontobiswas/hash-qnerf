"""The full pipeline. One class, switchable encoder and head."""
import torch
import torch.nn as nn

from .encoders import HashGrid, SinusoidalEncoder
from .quantum import ClassicalHead, QuantumHead
from .render import sample_along_rays, volume_render


class AmplitudeMLP(nn.Module):
    """Maps concatenated encodings to a unit-norm quantum state vector."""

    def __init__(self, in_dim, width, state_dim, n_layers=2, eps=1e-8):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(n_layers):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        layers += [nn.Linear(d, state_dim)]
        self.net = nn.Sequential(*layers)
        self.eps = eps
        self.last_min_norm = float("inf")

    def forward(self, x):
        v = self.net(x)
        norm = v.norm(dim=-1, keepdim=True)
        self.last_min_norm = float(norm.min().detach())
        return v / (norm + self.eps)


class RadianceField(nn.Module):
    def __init__(self, encoder="hash", head="quantum", n_qubits=8, depth=1,
                 mlp_width=64, mlp_layers=2, aabb=1.5, freeze_circuit=False,
                 hash_cfg=None, sin_n_freq=5, dir_n_freq=4,
                 classical_hidden=64):
        super().__init__()
        self.encoder_kind, self.head_kind, self.aabb = encoder, head, aabb
        state_dim = 2 ** n_qubits

        if encoder == "hash":
            cfg = dict(L=16, F=2, log2_T=14, N_min=16, N_max=2048)
            cfg.update(hash_cfg or {})
            self.spatial = HashGrid(**cfg)
        elif encoder == "sinusoidal":
            self.spatial = SinusoidalEncoder(n_freq=sin_n_freq)
        else:
            raise ValueError(encoder)

        self.directional = SinusoidalEncoder(n_freq=dir_n_freq)
        self.amp_mlp = AmplitudeMLP(
            self.spatial.out_dim + self.directional.out_dim,
            mlp_width, state_dim, n_layers=mlp_layers,
        )

        if head == "quantum":
            self.head = QuantumHead(n_qubits, depth, freeze_circuit=freeze_circuit)
        elif head == "classical":
            self.head = ClassicalHead(state_dim, hidden=classical_hidden)
        else:
            raise ValueError(head)

    # -- parameter accounting, used by the matching protocol ------------------
    def param_counts(self):
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        enc = sum(p.numel() for p in self.spatial.parameters() if p.requires_grad)
        head = sum(p.numel() for p in self.head.parameters() if p.requires_grad)
        mlp = sum(p.numel() for p in self.amp_mlp.parameters() if p.requires_grad)
        return dict(total=total, encoder=enc, amp_mlp=mlp, head=head)

    def normalise(self, pts):
        """World coords -> [0,1]^3 for the hash grid."""
        return (pts + self.aabb) / (2.0 * self.aabb)

    def forward(self, origins, directions, near, far, n_samples,
                perturb=True, track_active=False, white_background=True):
        pts, z_vals = sample_along_rays(origins, directions, near, far,
                                        n_samples, perturb)
        B, S, _ = pts.shape
        flat = pts.reshape(-1, 3)

        inside = (flat.abs() <= self.aabb).all(dim=-1)   # (B*S,)
        if self.encoder_kind == "hash":
            e_x = self.spatial(self.normalise(flat), track_active=track_active)
        else:
            e_x = self.spatial(flat)

        dirs = torch.nn.functional.normalize(directions, dim=-1)
        e_d = self.directional(dirs)[:, None, :].expand(B, S, -1).reshape(B * S, -1)

        amps = self.amp_mlp(torch.cat([e_x, e_d], dim=-1))
        rgb, sigma = self.head(amps)
        # Samples outside the scene bounding box contribute no density.
        sigma = sigma * inside.to(sigma.dtype)
        rgb = rgb.reshape(B, S, 3)
        sigma = sigma.reshape(B, S)
        return volume_render(rgb, sigma, z_vals, directions, white_background)
