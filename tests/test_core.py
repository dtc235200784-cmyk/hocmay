import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from anscl.augment import augment
from anscl.data import long_tail_counts, make_split
from anscl.losses import (DensityMemory, LossConfig, adaptive_weights, contrastive_loss,
                          pair_masks, ramp_lambda)


def unit(n, d=16, seed=0):
    return F.normalize(torch.randn(n, d, generator=torch.Generator().manual_seed(seed)), dim=1)


def test_long_tail_counts():
    c = long_tail_counts(2000, 100)
    assert c[0] == 2000 and c[-1] == 20 and (np.diff(c) < 0).all()


def test_split_is_disjoint_and_imbalanced():
    labels = np.repeat(np.arange(10), 6000)
    s = make_split(labels, seed=1, imbalance=100)
    assert not (set(s.lt_idx) & set(s.probe_idx)) and not (set(s.lt_idx) & set(s.val_idx))
    assert not (set(s.probe_idx) & set(s.val_idx))
    assert (np.bincount(labels[s.lt_idx], minlength=10) == s.counts).all()
    assert (np.bincount(labels[s.probe_idx]) == 100).all()
    assert s.counts[s.groups["many"]].min() > s.counts[s.groups["few"]].max()


def test_pair_masks():
    pos, neg = pair_masks(4)
    assert pos.tolist() == [4, 5, 6, 7, 0, 1, 2, 3]
    assert (neg.sum(1) == 6).all()


def test_simclr_matches_cross_entropy():
    z1, z2 = unit(8), unit(8, seed=1)
    z = torch.cat([z1, z2])
    logits = (z @ z.T / 0.2).fill_diagonal_(-1e9)
    expected = F.cross_entropy(logits, pair_masks(8)[0])
    got = contrastive_loss(z1, z2, LossConfig(method="simclr", tau=0.2))
    assert torch.allclose(expected, got, atol=1e-5)


def test_weights_mean_one_and_masked():
    z = unit(20)
    _, mask = pair_masks(10)
    rho = torch.rand(20) * 0.4 + 0.01
    w = adaptive_weights(z @ z.T, mask, rho, rho, LossConfig())["weight"]
    assert torch.allclose(w.sum(1), torch.full((20,), 18.0), atol=1e-3)
    assert (w[~mask] == 0).all()


def test_dense_anchor_filters_more():
    sim = unit(40) @ unit(40).T
    _, mask = pair_masks(20)
    cfg = LossConfig(fn_soft=1e-4)
    low = adaptive_weights(sim, mask, torch.full((40,), 0.02), torch.full((40,), 0.1), cfg)["keep"]
    high = adaptive_weights(sim, mask, torch.full((40,), 0.4), torch.full((40,), 0.1), cfg)["keep"]
    removed = lambda k: ((k < 0.4) & mask).float().sum(1).mean()
    assert removed(low) < removed(high)


def test_rare_negative_gets_more_weight():
    sim = torch.zeros(4, 4)
    _, mask = pair_masks(2)
    cfg = LossConfig(use_filter=False, use_hard=False)
    w = adaptive_weights(sim, mask, torch.full((4,), .1), torch.tensor([.4, .01, .4, .01]), cfg)["weight"]
    assert w[0, 1] > 0 and w[0, 2] == 0
    cfg = LossConfig(use_filter=False, use_hard=False)
    mask3 = torch.ones(1, 2, dtype=torch.bool)
    w = adaptive_weights(torch.zeros(1, 2), mask3, torch.tensor([.1]), torch.tensor([.4, .01]), cfg)["weight"]
    assert w[0, 1] > w[0, 0]


def test_all_components_off_equals_simclr():
    z1, z2 = unit(8), unit(8, seed=3)
    off = LossConfig(use_filter=False, use_hard=False, use_rare=False)
    a = contrastive_loss(z1, z2, off, torch.full((8,), .1), 1.0)
    b = contrastive_loss(z1, z2, LossConfig(method="simclr"))
    assert torch.allclose(a, b, atol=1e-5)


def test_memory_negatives_keep_total_weight():
    # Bộ nhớ chỉ chứa bản sao của chính các mẫu âm trong lô: mất mát không được đổi
    z1, z2 = unit(6), unit(6, seed=4)
    off = LossConfig(use_filter=False, use_hard=False, use_rare=False)
    a = contrastive_loss(z1, z2, off, torch.full((6,), .1), 1.0)
    mem = torch.cat([z1, z2])
    same = torch.eye(6, dtype=torch.bool).repeat(1, 2)
    b = contrastive_loss(z1, z2, off, torch.full((6,), .1), 1.0, (mem, torch.full((12,), .1), ~same))
    assert torch.allclose(a, b, atol=1e-5)


def test_memory_sample_excludes_self():
    mem = DensityMemory(50, 16)
    z = unit(50)
    mem.update(torch.arange(50), z, z)
    mem.refresh()
    pick, (bank, rho, valid) = mem.sample(torch.tensor([3, 7]), 50)
    assert len(set(pick.tolist())) == 50
    assert bank.shape == (50, 16) and (~valid).sum() == 2 and (rho > 0).all()


def test_ramp():
    cfg = LossConfig(warmup=.2, ramp=.2)
    assert ramp_lambda(.1, cfg) == 0 and abs(ramp_lambda(.3, cfg) - .5) < 1e-9 and ramp_lambda(.9, cfg) == 1


def test_density_higher_in_crowded_region():
    mem = DensityMemory(110, 16)
    a, b = unit(1, seed=5), unit(1, seed=9)
    crowd = F.normalize(a + 0.05 * torch.randn(100, 16), dim=1)
    sparse = F.normalize(b + 0.05 * torch.randn(10, 16), dim=1)
    z = torch.cat([crowd, sparse])
    mem.update(torch.arange(110), z, z)
    rho = mem.density(z)
    assert rho[:100].mean() > 3 * rho[100:].mean()


def test_loss_finite_and_differentiable():
    for m in ("simclr", "hcl", "ans"):
        z1 = unit(12).requires_grad_()
        loss = contrastive_loss(z1, unit(12, seed=2), LossConfig(method=m), torch.full((12,), .1), 1.0)
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(z1.grad).all()


def test_augment_range_and_shape():
    x = torch.rand(16, 1, 28, 28)
    a = augment(x)
    assert a.shape == x.shape and a.min() >= 0 and a.max() <= 1 and not torch.allclose(a, x)
