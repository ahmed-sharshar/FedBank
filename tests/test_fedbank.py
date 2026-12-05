"""Unit tests of FedBank's closed-form parts (CPU, a few seconds): python -m pytest -q tests"""
import csv
import gzip
import json

import pytest
import torch

from fedbank.config import Config
from fedbank.data import Stream
from fedbank.metrics import auc_score
from fedbank.model import HospitalModel
from fedbank.operator import compress, flatten, place_adapter, read
from fedbank.panels import select_panels
from fedbank.vit import VisionTransformer


def random_update(out, inp, k, r, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(k, out, r, generator=g, dtype=torch.float64), torch.randn(k, r, inp, generator=g, dtype=torch.float64)


def random_cov(n, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(4 * n, n, generator=g, dtype=torch.float64) * torch.linspace(0.1, 3.0, n, dtype=torch.float64)
    return x.T @ x


def effect_error(M, N, C):
    """||(M - N) C^{1/2}||_F^2 = tr((M - N) C (M - N)^T)."""
    D = M - N
    return float(torch.trace(D @ C @ D.T))


def test_operator_beats_svd_and_random_rank_k():
    b, a = random_update(30, 20, 3, 4)
    C = random_cov(20)
    bf, af = flatten(b, a)
    M = bf @ af
    B, A, _ = compress(b, a, C, 5)
    err = effect_error(M, B.double() @ A.double(), C)
    U, s, Vt = torch.linalg.svd(M)
    assert err <= effect_error(M, (U[:, :5] * s[:5]) @ Vt[:5], C) + 1e-6
    g = torch.Generator().manual_seed(3)
    for _ in range(20):   # Pi_k is the argmin over rank-k updates: no random rank-k projection of M does better
        Q, _ = torch.linalg.qr(torch.randn(30, 5, generator=g, dtype=torch.float64))
        assert err <= effect_error(M, Q @ Q.T @ M, C) + 1e-6


def test_read_equals_dense_operator():
    b, a = random_update(40, 25, 2, 6)
    C = random_cov(25)
    B1, A1 = read(b, a, C, 4)
    B2, A2, _ = compress(b, a, C, 4)
    assert torch.allclose(B1 @ A1, B2 @ A2, atol=1e-4)


def test_read_keeps_an_expert_within_rank_exactly():
    b, a = random_update(30, 20, 1, 3)
    B, A = read(b, a, random_cov(20), 5)                               # rank 3 <= 5: returned unchanged (zero-padded)
    assert B.shape == (30, 5) and torch.allclose((B @ A).double(), b[0] @ a[0], atol=1e-4)


def test_place_adapter_is_a_projection_of_the_current_weights():
    g = torch.Generator().manual_seed(4)
    W = torch.randn(24, 16, generator=g, dtype=torch.float64)
    G = torch.randn(24, 16, generator=g, dtype=torch.float64)
    B0, A0 = place_adapter(W, random_cov(16), G, 3, 12)
    Q, _ = torch.linalg.qr(B0.double())
    assert B0.shape == (24, 3) and A0.shape == (3, 16)
    assert torch.allclose(B0.double() @ A0.double(), Q @ Q.T @ W, atol=1e-4)   # B0 A0 = U U^T W_c


def tiny_model(rank=2, classes=3):
    torch.manual_seed(0)
    vit = VisionTransformer(img_size=32, patch_size=16, embed_dim=24, depth=1, num_heads=2).eval()
    for p in vit.parameters():
        p.requires_grad_(False)
    return HospitalModel(vit, Config(rank=rank), classes)


def test_placed_adapter_adds_exactly_zero():
    model = tiny_model()
    x = torch.randn(2, 3, 32, 32)
    peers = {s: (0.1 * torch.randn(2, m.out_features, model.cfg.rank_of(s[1])), torch.randn(2, model.cfg.rank_of(s[1]), m.in_features))
             for s, m in model.vit.adapted_layers().items()}
    model.install_start(peers, torch.full((2,), 0.5))
    with torch.no_grad():
        before = model.features(x)
        model.place_adapter({s: (torch.randn(m.out_features, model.cfg.rank_of(s[1])), torch.randn(model.cfg.rank_of(s[1]), m.in_features))
                             for s, m in model.vit.adapted_layers().items()})
        after = model.features(x)
    assert torch.allclose(before, after, atol=1e-5)


def test_peer_weights_are_trained_with_the_adapter():
    model = tiny_model()
    peers = {s: (0.1 * torch.randn(2, m.out_features, model.cfg.rank_of(s[1])), torch.randn(2, model.cfg.rank_of(s[1]), m.in_features))
             for s, m in model.vit.adapted_layers().items()}
    w = torch.full((2,), 0.5, requires_grad=True)
    model.install_start(peers, w)
    model(torch.randn(2, 3, 32, 32)).sum().backward()
    assert w.grad is not None and w.grad.shape == (2,)


def test_panels_are_disjoint_balanced_and_deterministic():
    records = [(f"img_{c}_{i}.png", c) for c in range(4) for i in range(30)]
    p1 = select_panels(records, range(4), task_id=7, seed=1)
    p2 = select_panels(records, range(4), task_id=7, seed=1)
    assert p1 == p2
    sets = [set(p for p, _ in p1[k]) for k in ("T", "G1", "G2")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert len(p1["G1"]) == len(p1["G2"]) == 2 * len(p1["T"])           # small hospital: 1:2:2
    assert [y for _, y in p1["G1"]] == [y for _, y in p1["G2"]]          # matched classes


def test_budgets_are_nested(tmp_path):
    rows = [(f"H/{c}_{i}.png", c, i) for c in range(3) for i in range(50)]
    with gzip.open(tmp_path / "task_01_train.csv.gz", "wt", newline="") as f:
        csv.writer(f).writerows([("path", "label", "rank")] + rows)
    with gzip.open(tmp_path / "task_01_test.csv.gz", "wt", newline="") as f:
        csv.writer(f).writerows([("path", "label"), ("H/t.png", 0)])
    (tmp_path / "stream.json").write_text(json.dumps(dict(name="toy", image_root="toy", tasks=[dict(
        name="H", family="f", num_classes=3, canonical_id=0, canonical_class_start=0, train="task_01_train.csv.gz",
        test="task_01_test.csv.gz")])))
    kept = {b: set(Stream(tmp_path, tmp_path, b).hospitals[0].train) for b in (2, 5, 10, 100)}
    assert kept[2] <= kept[5] <= kept[10] <= kept[100] and len(kept[2]) == 3 and len(kept[10]) == 3 * 5


@pytest.mark.parametrize("seed", range(3))
def test_auc_matches_pairwise_definition(seed):
    g = torch.Generator().manual_seed(seed)
    score = torch.randint(0, 5, (40,), generator=g).double()             # with ties
    pos = torch.rand(40, generator=g) > 0.5
    pairs = [(1.0 if s1 > s0 else 0.5 if s1 == s0 else 0.0) for s1 in score[pos] for s0 in score[~pos]]
    assert abs(auc_score(score, pos) - sum(pairs) / len(pairs)) < 1e-12
