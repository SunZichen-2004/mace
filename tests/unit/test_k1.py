import pytest
import torch

from mace.modules.k1 import PairRadial, ScalarSwiGLU, DistanceRadial


@pytest.mark.parametrize("size", [0, 1, 127, 128, 789])
def test_pair_radial(size):
    torch.manual_seed(7)
    net = PairRadial(4, 5, hidden=7, rank=16).double()
    x = torch.randn(size, 7, dtype=torch.float64, requires_grad=True)
    pairs = torch.randint(16, (size,))
    pairs[0:300:1] = 7
    expected = (
        net.head(x).view(size, 5, 16) * net.receiver[pairs // 4] * net.sender[pairs % 4]
    ).sum(-1)
    actual = net(x, pairs)
    torch.testing.assert_close(actual, expected)
    args = [x, *net.parameters()]

    def derivatives(y):
        grads = torch.autograd.grad(y.square().sum(), args, create_graph=True)
        return grads, torch.autograd.grad(grads[0].square().sum(), args)

    torch.testing.assert_close(derivatives(actual), derivatives(expected))


def test_ordered_density():
    net = DistanceRadial(3, 8, [64, 64, 64], 16)
    x = torch.randn(1, 8).expand(2, -1)
    radial, pair, logits = net(x, torch.eye(3), torch.tensor([[1, 0], [0, 1]]))
    assert pair.tolist() == [1, 3]
    torch.testing.assert_close(radial[0], radial[1])
    assert logits[0] != logits[1]


def test_scalar_residual():
    ffn = ScalarSwiGLU()
    x = torch.randn(5, 1280)
    torch.testing.assert_close(ffn(x), x)
    torch.nn.init.normal_(ffn.down.weight)
    assert not torch.equal(ffn(x)[:, :256], x[:, :256])
    assert torch.equal(ffn(x)[:, 256:], x[:, 256:])


def test_sandwich_scalar_residual():
    torch.manual_seed(42)
    ffn = ScalarSwiGLU(4, 8, sandwich_scale=0.1).double()
    old = ScalarSwiGLU(4, 8).double()
    x = torch.randn(3, 9, dtype=torch.double, requires_grad=True)
    torch.testing.assert_close(ffn(x), x)
    torch.nn.init.normal_(ffn.down.weight, std=5.0)
    old.load_state_dict(ffn.state_dict(), strict=True)
    delta = old(x)[:, :4] - x[:, :4]
    expected = delta * torch.rsqrt(delta.square().mean(1, keepdim=True) + 1e-6)
    y = ffn(x)
    torch.testing.assert_close(y[:, :4], x[:, :4] + 0.1 * expected)
    assert torch.equal(y[:, 4:], x[:, 4:])
    assert torch.autograd.gradgradcheck(ffn, x)
    zero = torch.zeros(3, 4, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradgradcheck(ffn.residual, zero)


@pytest.mark.parametrize("scale", [-1.0, float("inf"), float("nan")])
def test_sandwich_scale(scale):
    with pytest.raises(ValueError):
        ScalarSwiGLU(sandwich_scale=scale)


def test_matched_p1_stability():
    from mace.modules.k1 import campaign_config

    official = dict(
        dipole_cap=None, fukui_regularisation=0.0, potential_feature_mode="alpha_beta"
    )
    christmas = dict(
        dipole_cap=[2.0, 4.0],
        fukui_regularisation=0.1,
        potential_feature_mode="charge_spin",
        cueq_config=None,
    )
    baseline = campaign_config(official, christmas, "p1")
    matched = campaign_config(official, christmas, "p1", matched_polar_stability=True)
    assert baseline == dict(official, cueq_config=None)
    assert matched == dict(baseline, dipole_cap=[2.0, 4.0], fukui_regularisation=0.1)
    assert matched["dipole_cap"] is not christmas["dipole_cap"]


@pytest.mark.parametrize(
    "name,correlations",
    [
        ("k1", [3, 3, 2, 2]),
        ("k2", [3, 3, 2, 2]),
        ("k3", [1, 1, 1, 1]),
        ("k4-3l", [3, 3, 2]),
        ("k4-2l", [3, 3]),
        ("k5", [3, 3, 2, 2]),
    ],
)
def test_ablation_config(name, correlations):
    from collections import defaultdict
    from mace.modules.k1 import campaign_config

    cfg = campaign_config({}, defaultdict(lambda: None), name)
    assert cfg["correlation"] == correlations
    assert cfg["num_interactions"] == len(correlations)
    assert cfg["k1_scalar_ffn"] == (name != "k2")
    assert cfg["k1_factorized_radial"] == (name != "k5")
    assert cfg["k1_sandwich_scale"] == 0.1
    assert cfg["angular_cutoffs"] == [6.0, 5.0, 4.5, 4.0]
    assert cfg["mixed_electron_readout"]


@pytest.mark.parametrize("depth", [4, 6, 8])
def test_b_c3_config(depth):
    from collections import defaultdict
    from mace.modules.k1 import campaign_config

    official = {"num_bessel": 8}
    christmas = defaultdict(lambda: None)
    k5 = campaign_config(official, christmas, "k5")
    cfg = campaign_config(official, christmas, f"b{depth}-c3")
    assert cfg == dict(
        k5,
        num_interactions=depth,
        correlation=[3] * depth,
        k1_polar_width=128,
        num_bessel=16,
        radial_MLP=[128] * 3,
    )
    assert k5["num_bessel"] == 8
    assert "k1_polar_width" not in k5


def test_b8_correlation():
    from collections import defaultdict
    from mace.modules.k1 import campaign_config

    christmas = defaultdict(lambda: None)
    c3 = campaign_config({}, christmas, "b8-c3")
    assert campaign_config({}, christmas, "b8") == dict(
        c3, correlation=[3, 3, 2, 2, 2, 2, 2, 2]
    )


@pytest.mark.parametrize("name", ["c0", "c1"])
def test_c_config(name):
    from collections import defaultdict
    from e3nn import o3
    from mace.modules.k1 import campaign_config

    source = defaultdict(lambda: None)
    b4 = campaign_config({}, source, "b4")
    cfg = campaign_config({}, source, name)
    assert cfg == dict(
        b4,
        hidden_irreps=o3.Irreps("512x0e+256x1o+128x2e"),
        edge_irreps=o3.Irreps("64x0e+64x1o+64x2e"),
        angular_cutoffs=[6.0] * 4 if name == "c1" else b4["angular_cutoffs"],
        separate_angular_degrees=True,
        nlh_repulsion=True,
    )
