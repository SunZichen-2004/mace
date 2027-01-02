import math

import pytest
import torch
from scipy.constants import angstrom, elementary_charge, epsilon_0

from mace.modules.nlh import NLHBasis


@pytest.mark.parametrize("numbers", [[1, 1], [6, 8], [92, 1], [14, 14]])
def test_nlh(numbers):
    species = sorted(set(numbers))
    basis = NLHBasis(species, 6.0)
    attrs = torch.eye(len(species))[[species.index(z) for z in numbers]]
    edges = torch.tensor([[0, 1], [1, 0]])
    inner, outer = basis.table[0, -1, 6:].tolist()

    def pair(r):
        y = basis(r.expand(2, 1), attrs, edges)
        torch.testing.assert_close(y[0], y[1])
        return y.sum()

    assert pair(torch.tensor(inner, dtype=torch.double)).item() == pytest.approx(30)
    assert pair(torch.tensor(outer, dtype=torch.double)).item() == 0
    for x in (inner / 2, inner, (inner + outer) / 2, outer, outer + 0.1):
        r = torch.tensor(x, dtype=torch.double, requires_grad=True)
        assert torch.autograd.gradcheck(pair, r)
        assert torch.autograd.gradgradcheck(pair, r, eps=1e-7, atol=1e-4)
        assert torch.autograd.grad(pair(r), r)[0] <= 0
    assert not basis(torch.empty(0, 1), attrs, edges[:, :0]).any()


def test_hydrogen():
    basis = NLHBasis([1], 6.0)
    r = 0.1
    k = elementary_charge / (4 * math.pi * epsilon_0 * angstrom)
    expected = k / r * (-8.99999 * math.exp(-9.55658*r) + 9.99999 * math.exp(-8.89086*r))
    result = basis(torch.full((2,), r, dtype=torch.double), torch.ones(2, 1),
                   torch.tensor([[0, 1], [1, 0]]))
    assert result.sum().item() == pytest.approx(expected)


def test_unsupported():
    with pytest.raises(ValueError):
        NLHBasis([0, 93], 6.0)
    with pytest.raises(ValueError):
        NLHBasis([1, 6], 0.01)
