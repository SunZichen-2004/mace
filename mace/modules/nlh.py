"""Nordlund, Lehtola and Hobler, Phys. Rev. A 111, 032818 (2025), Table I."""

from pathlib import Path

import numpy as np
import torch
from scipy.constants import angstrom, elementary_charge, epsilon_0


def coefficients():
    rows = np.loadtxt(Path(__file__).with_name("nlh.csv"), delimiter=",")
    i, j = np.triu_indices(92)
    if not np.array_equal(rows[:, :2], np.stack((i, j), axis=1) + 1):
        raise ValueError("Incomplete or unordered NLH pair table")
    k = elementary_charge / (4 * np.pi * epsilon_0 * angstrom)
    a = rows[:, 2:5] * (k * (i + 1) * (j + 1))[:, None]
    b = rows[:, 5:]
    lo = np.zeros((len(rows), 2))
    hi = np.full_like(lo, 6.0)
    for _ in range(55):
        r = (lo + hi) / 2
        v = (a[:, None] * np.exp(-r[:, :, None] * b[:, None])).sum(-1) / r
        above = v > [30.0, 10.0]
        lo = np.where(above, r, lo)
        hi = np.where(above, hi, r)
    if not (np.allclose(v, [30, 10]) and np.all(r[:, 0] < r[:, 1])):
        raise ValueError("Invalid NLH switching radii")
    table = np.zeros((93, 93, 8))
    table[i + 1, j + 1] = table[j + 1, i + 1] = np.column_stack((a, b, r))
    return torch.from_numpy(table)


class NLHBasis(torch.nn.Module):
    """Fixed pair energy in eV on a directed neighbor list with distances in Å."""

    def __init__(self, atomic_numbers, cutoff):
        super().__init__()
        z = torch.as_tensor(atomic_numbers, dtype=torch.long, device="cpu")
        if not len(z) or z.min() < 1 or z.max() > 92:
            raise ValueError("NLH supports atomic numbers 1 through 92")
        table = coefficients()[z[:, None], z]
        if table[..., 7].max() > cutoff:
            raise ValueError("Neighbor cutoff is shorter than the NLH support")
        self.register_buffer("table", table)

    def forward(self, lengths, attrs, edges):
        species = attrs.argmax(-1)
        src, dst = edges
        r = lengths.reshape(-1).double()
        i, j = species[src], species[dst]
        active = torch.nonzero(r < self.table[i, j, 7]).flatten()
        a, b, bounds = self.table[i[active], j[active]].double().split([3, 3, 2], -1)
        r = r[active]
        # Evaluate the switch from the outer endpoint to avoid cancellation.
        u = ((bounds[:, 1] - r) / (bounds[:, 1] - bounds[:, 0])).clamp(0, 1)
        switch = u**4 * (35 + u * (-84 + u * (70 - 20 * u)))
        v = (a * torch.exp(-b * r[:, None])).sum(-1) / r
        return r.new_zeros(len(attrs)).index_add(0, dst[active], 0.5 * switch * v)
