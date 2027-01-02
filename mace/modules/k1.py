"""Scalar residuals and ordered-pair radial factors for Post-ACE."""

import torch
from torch import nn
from torch.nn import functional as F

from .radial import RadialMLP


class ScalarSwiGLU(nn.Module):
    def __init__(self, width=256, hidden=1024, sandwich_scale=0.0):
        super().__init__()
        self.width = width
        if not 0.0 <= sandwich_scale < float("inf"):
            raise ValueError("sandwich_scale must be finite and nonnegative")
        self.sandwich_scale = sandwich_scale
        self.norm = nn.RMSNorm(width, eps=1e-6)
        self.up_gate = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)
        nn.init.zeros_(self.down.weight)

    def residual(self, delta):
        scale = getattr(self, "sandwich_scale", 0.0)
        if scale == 0.0:
            return delta
        return scale * F.rms_norm(delta, (self.width,), eps=self.norm.eps)

    def forward(self, h):
        s, tensors = h[:, : self.width], h[:, self.width :]
        up, gate = self.up_gate(self.norm(s)).chunk(2, dim=-1)
        delta = self.down(up * F.silu(gate))
        return torch.cat((s + self.residual(delta), tensors), dim=-1)


class PairRadial(nn.Module):
    """Contract the rank index once per distinct directed chemical pair."""

    def __init__(self, elements, channels, hidden=64, rank=16):
        super().__init__()
        self.channels = channels
        self.elements = elements
        self.rank = rank
        self.receiver = nn.Parameter(torch.empty(elements, channels, rank))
        self.sender = nn.Parameter(torch.empty_like(self.receiver))
        # Unit expected squared norm for each rank vector of products.
        for factor in (self.receiver, self.sender):
            nn.init.normal_(factor, std=rank**-0.25)
        self.head = nn.Linear(hidden, channels * rank)

    def forward(self, x, pair):
        if self.channels == 1 or x.size(0) < 128:
            a = self.receiver.index_select(0, pair // self.elements)
            b = self.sender.index_select(0, pair % self.elements)
            f = self.head(x).view(len(x), self.channels, self.rank)
            return (a * b * f).sum(-1)
        # Sort once into tiles containing edges of a single species pair.
        keys, order = pair.sort()
        types, inverse, counts = torch.unique_consecutive(
            keys, return_inverse=True, return_counts=True
        )
        a = self.receiver.index_select(0, types // self.elements)
        b = self.sender.index_select(0, types % self.elements)
        coeff = (a * b).transpose(0, 1)
        w = self.head.weight.view(self.channels, self.rank, -1)
        weights = torch.bmm(coeff, w).transpose(0, 1)
        bias = (coeff * self.head.bias.view(self.channels, 1, self.rank)).sum(-1).T
        tile = 256
        blocks = (counts + tile - 1) // tile
        ids = torch.arange(len(types), device=x.device).repeat_interleave(blocks)
        pad = blocks * tile - counts
        index = torch.arange(len(x), device=x.device) + (pad.cumsum(0) - pad)[inverse]
        original = torch.empty_like(index).scatter_(0, order, index)
        padded = x.new_zeros(len(ids) * tile, x.size(1)).index_copy(0, original, x)
        out = torch.bmm(padded.view(len(ids), tile, -1), weights[ids].transpose(1, 2))
        out = out + bias[ids, None, :]
        return out.flatten(0, 1).index_select(0, original)


class DistanceRadial(nn.Module):
    def __init__(self, elements, basis, widths, rank):
        super().__init__()
        self.trunk = RadialMLP([basis, *widths], activate_last=True)
        self.density = RadialMLP([basis, widths[0]], activate_last=True)
        self.density_head = PairRadial(elements, 1, widths[0], rank)

    def forward(self, basis, attrs, edges):
        z = attrs.argmax(-1)
        pair = z[edges[1]] * self.density_head.elements + z[edges[0]]
        return self.trunk(basis), pair, self.density_head(self.density(basis), pair)


K_CORRELATIONS = {
    "k1": (3, 3, 2, 2),
    "k2": (3, 3, 2, 2),
    "k3": (1, 1, 1, 1),
    "k4-3l": (3, 3, 2),
    "k4-2l": (3, 3),
    "k5": (3, 3, 2, 2),
    "b4-c3": (3,) * 4,
    "b6-c3": (3,) * 6,
    "b8-c3": (3,) * 8,
    "b8": (3, 3, 2, 2, 2, 2, 2, 2),
    "b4": (3, 3, 2, 2),
    "c0": (3, 3, 2, 2),
    "c1": (3, 3, 2, 2),
    "b6": (3, 3, 2, 2, 2, 2),
}


def campaign_config(
    official, christmas, variant, *, sandwich_scale=0.1, matched_polar_stability=False
):
    """Build matched configurations from released architecture metadata."""
    from e3nn import o3
    from .blocks import PostACEResidualInteractionBlock

    if variant not in ("p1", "p15") and variant not in K_CORRELATIONS:
        raise ValueError(variant)
    cfg = dict(official, cueq_config=christmas["cueq_config"])
    if variant == "p1":
        if matched_polar_stability:
            cfg["dipole_cap"] = list(christmas["dipole_cap"])
            cfg["fukui_regularisation"] = christmas["fukui_regularisation"]
        return cfg
    for key in (
        "potential_feature_mode",
        "spin_field_alpha",
        "fukui_regularisation",
        "fixedpoint_update_config",
        "field_feature_widths",
        "field_feature_norms",
        "dipole_cap",
        "num_recursion_steps",
        "atomic_multipoles_max_l",
        "atomic_multipoles_smearing_width",
        "field_feature_max_l",
    ):
        cfg[key] = christmas[key]
    cfg.update(
        mixed_electron_readout=True,
        field_readout_config={"type": "OneBodyNoFeildTPMLPFieldReadout"},
        recompute_field_after_scf=False,
    )
    if variant in K_CORRELATIONS:
        schedule = K_CORRELATIONS[variant]
        cfg.update(
            k1_scalar_ffn=variant != "k2",
            k1_factorized_radial=variant != "k5",
            k1_backbone=True,
            k1_sandwich_scale=sandwich_scale,
            hidden_irreps=o3.Irreps("256x0e+128x1o+128x2e"),
            edge_irreps=o3.Irreps("64x0e+64x1o+32x2e"),
            interaction_cls=PostACEResidualInteractionBlock,
            interaction_cls_first=PostACEResidualInteractionBlock,
            num_interactions=len(schedule),
            max_ell=3,
            correlation=list(schedule),
            radial_MLP=[64, 64, 64],
            use_edge_irreps_first=True,
            angular_cutoffs=[6.0, 5.0, 4.5, 4.0],
            apply_cutoff=False,
        )
        if variant.startswith(("b", "c")):
            cfg.update(
                k1_factorized_radial=False,
                k1_polar_width=128,
                num_bessel=16,
                radial_MLP=[128, 128, 128],
            )
        if variant in ("c0", "c1"):
            cfg.update(
                hidden_irreps=o3.Irreps("512x0e+256x1o+128x2e"),
                edge_irreps=o3.Irreps("64x0e+64x1o+64x2e"),
                separate_angular_degrees=True,
                nlh_repulsion=True,
            )
            if variant == "c1":
                cfg["angular_cutoffs"] = [6.0] * 4
    return cfg
