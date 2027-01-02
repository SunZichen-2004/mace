import numpy as np
import pytest
import torch
from e3nn import o3

from mace import modules
from mace.modules.blocks import AngularMessageBlock
from mace.modules.radial import AngularCutoff, PolynomialCutoff
from mace.tools.scripts_utils import extract_config_mace_model
from mace.tools.torch_tools import default_dtype


def test_angular_cutoff():
    with default_dtype("float64"):
        fn = AngularCutoff([6, 6, 5, 4.5], 6, 3, 5)
        r = torch.tensor([[0.0], [2.0], [4.5], [5.0], [6.0], [7.0]], requires_grad=True)
        values = fn(r)
        for i, radius in enumerate((6.0, 5.0, 4.5)):
            v = values[:, i : i + 1]
            torch.testing.assert_close(v, PolynomialCutoff(radius, 5)(r))
            slope = torch.autograd.grad(v.sum(), r, create_graph=True)[0]
            second = torch.autograd.grad(slope.sum(), r, retain_graph=True)[0]
            for x in (v, slope, second):
                assert torch.count_nonzero(x[r >= radius]) == 0
        for radii in ([6, 6, 5, 4, 4], [6, 5, 6], [6, 0, 0], [6, 6, np.nan]):
            with pytest.raises(ValueError):
                AngularCutoff(radii, 6, len(radii) - 1, 5)


def test_degree_four_prunes_before_tp():
    sh = o3.Irreps.spherical_harmonics(4)
    group = AngularMessageBlock(4, 5, 3, o3.Irreps("2x0e"), sh, sh, None)
    edges = torch.tensor([[0, 1, 2], [2, 0, 0]])
    x, y, r = torch.randn(3, 2), torch.randn(3, 25), torch.randn(3, 3)
    counts = []
    hook = group.tp.register_forward_pre_hook(
        lambda _, args: counts.append(len(args[0]))
    )
    scales = AngularCutoff([6, 6, 5, 4, 3], 6, 4, 5)(
        torch.tensor([[1.0], [3.0], [4.0]])
    )[:, -1]
    out = group(x, y, r, edges, scales)
    empty = group(x, y, r, edges, torch.zeros_like(scales))
    hook.remove()
    assert counts == [1, 0]
    assert not empty.any()
    messages = group.tp(x[edges[0]], y[:, 16:], group.weights(r) * scales[:, None])
    expected = torch.zeros_like(out).index_add(0, edges[1], messages)
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("keep_last", [False, True])
@pytest.mark.parametrize("separate", [False, True])
def test_gate_force_and_equivariance(keep_last, separate):
    with default_dtype("float64"):
        torch.manual_seed(4)
        cls = modules.PostACEResidualInteractionBlock
        model = modules.ScaleShiftMACE(
            r_max=4.0,
            num_bessel=4,
            num_polynomial_cutoff=5,
            max_ell=2,
            interaction_cls=cls,
            interaction_cls_first=cls,
            num_interactions=3,
            num_elements=2,
            hidden_irreps=o3.Irreps("4x0e+3x1o+2x2e"),
            edge_irreps=o3.Irreps("3x0e+2x1o+1x2e"),
            MLP_irreps=o3.Irreps("4x0e"),
            atomic_energies=np.zeros(2),
            avg_num_neighbors=3.0,
            atomic_numbers=[1, 8],
            correlation=3,
            gate=torch.nn.functional.silu,
            radial_MLP=[8],
            angular_cutoffs=[4.0, 4.0, 1.3],
            separate_angular_degrees=separate,
            atomic_inter_scale=1.0,
            atomic_inter_shift=0.0,
            use_agnostic_product=True,
            use_edge_irreps_first=True,
            use_reduced_cg=False,
            keep_last_layer_irreps=keep_last,
        )
        config = extract_config_mace_model(model)
        assert len(model.interactions[0].groups) == (3 if separate else 2)
        assert config["angular_cutoffs"] == [4.0, 4.0, 1.3]
        assert config["keep_last_layer_irreps"] == keep_last
        modules.ScaleShiftMACE(**config).load_state_dict(model.state_dict())
        assert model.products[0].post_gate.irreps_gates.num_irreps == 5
        xyz = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-0.2, 0.9, 0.1]])
        edges = torch.tensor([[0, 1, 2, 0, 1, 2], [1, 2, 0, 2, 0, 1]])

        def evaluate(pos, index=edges):
            return model(
                dict(
                    positions=pos.clone(),
                    node_attrs=torch.eye(2)[[1, 0, 0]],
                    edge_index=index,
                    shifts=torch.zeros(6, 3),
                    cell=torch.eye(3),
                    ptr=torch.tensor([0, 3]),
                    batch=torch.zeros(3, dtype=torch.long),
                ),
                training=True,
            )

        layer = model.interactions[0]
        assert layer.alpha.item() == 20 and layer.beta.item() == 0
        with torch.no_grad():
            layer.beta.fill_(0.7)
        values = {}

        def save(name):
            def capture(module, inputs, output):
                values[name] = output

            return capture

        hooks = [
            getattr(layer, name).register_forward_hook(save(name))
            for name in ("density_fn", "linear_1", "linear_res")
        ]
        hooks.append(
            layer.reshape.register_forward_pre_hook(
                lambda module, args: values.update(before_ace=args[0])
            )
        )
        out = evaluate(xyz)
        for handle in hooks:
            handle.remove()
        lengths = (xyz[edges[0]] - xyz[edges[1]]).norm(dim=1, keepdim=True)
        density = torch.zeros(3, 1).index_add(
            0,
            edges[1],
            PolynomialCutoff(4.0, 5)(lengths) * values["density_fn"].square().tanh(),
        )
        expected = values["linear_res"] + values["linear_1"] / (20 + 0.7 * density)
        torch.testing.assert_close(values["before_ace"], expected)
        rotation = -o3.rand_matrix()
        rotated = evaluate(xyz @ rotation, edges.flip(1))
        torch.testing.assert_close(out["energy"], rotated["energy"])
        torch.testing.assert_close(out["forces"] @ rotation, rotated["forces"])
        delta = torch.zeros_like(xyz)
        delta[1, 0] = 1e-5
        diff = evaluate(xyz + delta)["energy"] - evaluate(xyz - delta)["energy"]
        torch.testing.assert_close(-diff[0] / 2e-5, out["forces"][1, 0])
        out["forces"].square().sum().backward()
        assert layer.density_fn.net[0].weight.grad.abs().sum() > 0
        for layer in model.interactions:
            assert layer.alpha.grad.abs() > 0 and layer.beta.grad.abs() > 0
            grad = layer.radial.net[0].weight.grad
            assert grad.isfinite().all() and grad.abs().sum() > 0
