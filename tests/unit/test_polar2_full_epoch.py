import numpy as np
import pytest
import torch
from torch.utils.data import ConcatDataset
from mace.data.polar2_dataset import Polar2Dataset, Polar2BatchSampler
from mace.data.polar2_epoch import permute_indices, epoch_plan
from mace.tools.polar2_metrics import Polar2Metrics
from mace.modules.polar2_loss import POLAR2Loss
from types import SimpleNamespace


def source(name, n, batch, probability):
    d = Polar2Dataset.__new__(Polar2Dataset)
    d.name, d.ends, d.limit = name, np.array([n]), None
    d.batch_size, d.sample_probability = batch, probability
    return d


@pytest.mark.parametrize('size', [1, 2, 3, 17, 32, 1031, 10003])
def test_bijective_shuffle(size):
    ids = permute_indices(np.arange(size), size, 33)
    assert np.array_equal(np.sort(ids), np.arange(size))
    assert np.array_equal(ids[::7], permute_indices(np.arange(size)[::7], size, 33))


def test_full_epoch_covers_each_record_once_with_disjoint_rank_tails(monkeypatch):
    monkeypatch.delenv('POLAR2_SAMPLING_CONTROL', raising=False)
    data = ConcatDataset([source('a', 1031, 8, 1031/1398), source('b', 367, 4, 367/1398)])
    batches = []
    for rank in range(16):
        sampler = Polar2BatchSampler(data, -1, rank, 16, 91)
        sampler.set_epoch(2)
        rows = list(sampler)
        assert len(rows) == len(sampler)
        assert all(1 <= len(x) <= (8 if x[0] < 1031 else 4) for x in rows)
        batches.append(rows)
    ids = [i for rank in batches for row in rank for i in row]
    assert sorted(ids) == list(range(len(data)))
    for step in zip(*batches):
        ids = [i for rank in step for i in rank]
        assert len(ids) == len(set(ids))
        assert len(set(i < 1031 for i in ids)) == 1
    sampler.set_epoch(3)
    assert list(sampler) != batches[15]


def test_validation_has_no_padding_no_missing_tail_or_collective_requirement():
    data = source('a', 137, 3, 1)
    ids = []
    for rank in range(16):
        sampler = Polar2BatchSampler(data, rank=rank, world_size=16, validation=True)
        rows = list(sampler)
        assert len(rows) == len(sampler)
        ids += [i for row in rows for i in row]
    assert sorted(ids) == list(range(137))


def test_adaptive_oversampling_preserves_full_base_pass(tmp_path, monkeypatch):
    import json
    control = tmp_path/'control.json'
    control.write_text(json.dumps({'weights': {'a': .5, 'b': .4, 'spin': .1}}))
    monkeypatch.setenv('POLAR2_SAMPLING_CONTROL', str(control))
    data = ConcatDataset([source('a', 800, 8, .8), source('b', 200, 4, .2), source('spin', 100, 4, 0)])
    sampler = Polar2BatchSampler(data, -1, world_size=2)
    assert [p['target'] for p in epoch_plan(sampler)] == [800, 640, 160]
    all_ids=[]
    for rank in range(2):
        sampler.rank=rank
        all_ids.extend(i for row in sampler for i in row)
    assert set(range(1000)).issubset(all_ids)
    assert len(all_ids)==1600


def batch_for_metrics(n):
    b=SimpleNamespace(ptr=torch.arange(n+1)*2,batch=torch.arange(n).repeat_interleave(2),
        MM_batch=torch.empty(0,dtype=torch.long),weight=torch.ones(n),num_graphs=n)
    for name, shape in dict(energy=(n,),forces=(2*n,3),MM_forces=(0,3),dipole=(n,3),
            quadrupole=(n,3,3),spin_dipole=(n,3),spin_quadrupole=(n,3,3),polarizability=(n,3,3)).items():
        setattr(b,name,torch.zeros(shape));setattr(b,name+'_weight',torch.zeros(n))
    b.energy_weight[:]=1;b.forces_weight[:]=1
    return b


def test_streaming_exact_loss_and_metrics_are_batch_partition_independent():
    loss=POLAR2Loss()
    def accumulate(sizes):
        m=Polar2Metrics(loss,'cpu');start=0
        for n in sizes:
            b=batch_for_metrics(n)
            e=torch.arange(start+1,start+n+1,dtype=torch.float32)
            f=e.repeat_interleave(2)[:,None].expand(-1,3)
            m.update(b,{'energy':e,'forces':f});start+=n
        return m.compute()
    a=accumulate([7]);b=accumulate([3,3,1])
    assert dict(a[1])==dict(b[1])
    assert a[1]['num_configs']==7
    assert a[1]['mae_e_per_atom']==2
    assert a[0]==pytest.approx(10*2+10*20)


def test_molecular_dipoles_match_across_microbatches_and_validation():
    loss = POLAR2Loss(energy_weight=0, forces_weight=0, dipole_weight=2, spin_dipole_weight=3)
    metrics = Polar2Metrics(loss, "cpu")
    counts = loss.component_counts(batch_for_metrics(3), ddp=False)
    assert counts["dipole"] == counts["spin_dipole"] == 3
    totals = {"dipole": 0, "spin_dipole": 0}
    for size in (2, 1):
        batch = batch_for_metrics(size)
        pred = {"energy": torch.zeros(size, requires_grad=True)}
        if size == 2:
            batch.ptr = torch.tensor([0, 1, 10])
            batch.weight[1] = 0.5
            batch.dipole_weight = torch.ones(2, 3)
            batch.spin_dipole_weight[1] = 2
            batch.spin_dipole[0] = float("nan")
            pred.update(
                dipole=torch.tensor([[3., 4., 0.], [3., 4., 0.]], requires_grad=True),
                total_dipole_from_electric_field=torch.tensor(
                    [[0., 0., -2.], [0., 0., 0.]], requires_grad=True
                ),
                spin_dipole=torch.tensor([[1.e6, 0., 0.], [0., 5., 12.]], requires_grad=True),
            )
        parts = loss.weighted_components(batch, pred, ddp=False, global_counts=counts)
        for name in totals:
            totals[name] += parts[name].item()
        sum(parts.values()).backward()
        if size == 2:
            for key in ("dipole", "total_dipole_from_electric_field", "spin_dipole"):
                assert torch.isfinite(pred[key].grad).all()
                assert pred[key].grad.abs().sum() > 0
            assert pred["spin_dipole"].grad[0].count_nonzero() == 0
            assert pred["total_dipole_from_electric_field"].grad[1].count_nonzero() == 0
        metrics.update(batch, pred)
    assert totals["dipole"] == pytest.approx((5 + 2 + 0.5 * 5) / 3)
    assert totals["spin_dipole"] == pytest.approx(13)
    _, aux = metrics.compute()
    for name, value in totals.items():
        assert aux["loss_" + name] == pytest.approx(value)
