"""One hospital joining the federation (Algorithm 1 of the paper): Read, Weigh, Learn, Publish.

Hospital t sees only its own labelled images and the experts published before it joined. It

1. Read     passes its panel through W0 + (1/K) sum_k E_k, measures the second moments C_t of every adapted matrix
            there, and reads every peer separately into rank r:  E~_k = Pi_r(E_k; C_t);
2. Weigh    installs the read peers as the frozen start S_t(w) = sum_k w_k E~_k, with one trainable weight per peer
            (w_k = 1/K at the start, trained with the adapter on the same loss and mini-batches);
3. Learn    places its own rank-r adapter where the current weights W_c = W0 + S_t(w) act most on its tokens and its
            loss pulls hardest (operator.place_adapter), net zero (B^0 A^0 subtracted), and trains the adapter, the
            peer weights and the head with class-weighted cross-entropy;
4. Publish  compresses its trained update U_t = S_t(w) + B A - B^0 A^0 to rank R = 3r with the operator under the
            second moments C_t* of its trained network, and publishes it once. The head stays local.
The first hospital has no peers: its start is empty and W_c = W0.
"""
from __future__ import annotations

import logging
import time

import torch
import torch.nn.functional as F

from . import data as D
from .head import gradient_step_head, scale_head
from .metrics import evaluate
from .model import HospitalModel, as_factors
from .operator import compress, place_adapter, read, second_moments
from .panels import build_panels
from .utils import CosineSchedule, seed_everything


def mean_of_peers(experts, device):
    """{site: (B (1, out, sum k r), A)}: (1/K) sum_k E_k as one flattened summand (the network the Read step measures)."""
    out, w = {}, 1.0 / len(experts)
    for expert in experts:
        for site, (b, a) in expert.items():
            b = (w * b.to(device).float()).permute(1, 0, 2).reshape(1, b.shape[1], -1)
            a = a.to(device).float().reshape(1, -1, a.shape[-1])
            out[site] = (torch.cat([out[site][0], b], 2), torch.cat([out[site][1], a], 1)) if site in out else (b, a)
    return out


@torch.no_grad()
def provisional_adapter(mean, cov, cfg):
    """{site: (B, A)} of a net-zero placeholder adapter, used only for the head step and the gradient of Learn and then
    replaced by the placed adapter: the read mean of the peers, Pi_r((1/K) sum_k E_k; C_t), with unit directions at
    norm 1.5. Being net zero it changes nothing in exact arithmetic; the paper's runs computed it (it changes the
    floating-point rounding of the forward pass), so ``replay_paper_numerics`` keeps it to reproduce them exactly."""
    out = {}
    for site, (b, a) in mean.items():
        b, a, _ = compress(b, a, cov[site], cfg.rank_of(site[1]))
        u, v = b / b.norm(dim=0, keepdim=True).clamp_min(1e-12), a / a.norm(dim=1, keepdim=True).clamp_min(1e-12)
        out[site] = ((1.5 * u).contiguous(), (1.5 * v).contiguous())
    return out


def mean_gradients(model, panel):
    """{site: G}: the image-mean cross-entropy gradient w.r.t. every frozen adapted matrix, at the current network."""
    modules = model.vit.adapted_layers()
    weights = [m.weight for m in modules.values()]
    device = weights[0].device
    count = sum(len(y) for _, y in panel)
    grads = [torch.zeros_like(w) for w in weights]
    for w in weights:
        w.requires_grad_(True)
    try:
        for x, y in panel:
            loss = F.cross_entropy(model(x.to(device)), y.to(device), reduction="sum") / count
            for accumulator, g in zip(grads, torch.autograd.grad(loss, weights)):
                accumulator.add_(g.detach())
    finally:
        for w in weights:
            w.requires_grad_(False)
    return dict(zip(modules, grads))


def join(hospital, stream, bank, backbone, cfg, device):
    """Hospital ``hospital`` joins: returns (its record, its published expert)."""
    started = time.perf_counter()
    seed_everything(cfg.seed + 97 * hospital.canonical_id)
    model = HospitalModel(backbone, cfg, hospital.num_classes)
    modules = backbone.adapted_layers()
    panels = build_panels(stream, hospital, cfg)
    panel = panels["T"] + panels["G1"] + panels["G2"]
    peers = bank.peers(stream, hospital, cfg.scope)
    record = dict(hospital=hospital.name, position=hospital.index + 1, family=hospital.family, budget=cfg.budget,
                  seed=cfg.seed, n_train=len(hospital.train), n_test=len(hospital.test),
                  classes=hospital.num_classes, peers=[name for name, _ in peers])

    # ---------------------------------------------------------------- 1. Read, 2. Weigh
    if peers:
        experts = [e for _, e in peers]
        mean = mean_of_peers(experts, device)
        cov = second_moments(model, panel, as_factors(mean), device)
        if cfg.replay_paper_numerics:
            model.place_adapter(provisional_adapter(mean, cov, cfg))
        start = {}
        for site in model.sites:
            parts = [read(e[site][0].to(device).float(), e[site][1].to(device).float(), cov[site], cfg.rank_of(site[1]))
                     for e in experts]
            start[site] = (torch.stack([b for b, _ in parts]), torch.stack([a for _, a in parts]))
        weights = torch.full((len(experts),), 1.0 / len(experts), device=device, requires_grad=cfg.mix == "learned")
        model.install_start(start, weights)
        del cov, start, mean

    # ---------------------------------------------------------------- 3. Learn
    record["head_step"] = gradient_step_head(model, panel, device)      # the head at W_c (gradient step from zero)
    model.eval()
    grads = mean_gradients(model, panels["G1"] + panels["G2"])
    start = model.weighted_start()
    cov = second_moments(model, panel, as_factors(start) if start else None, device)   # C_t' at W_c
    init = {}
    for site in model.sites:
        w_c = modules[site].weight.detach().double()
        if site in start:
            w_c = w_c + torch.einsum("kor,kri->oi", start[site][0].double(), start[site][1].double())
        r = cfg.rank_of(site[1])
        init[site] = place_adapter(w_c, cov[site], grads[site], r, cfg.pool_mult * r)
    model.place_adapter(init)
    del grads, cov, start, init
    scale_head(model, stream, hospital, cfg, device)

    adapter, head, mix = model.trainable_parameters()
    groups = [dict(params=adapter, lr=cfg.lr), dict(params=head, lr=cfg.head_lr)]
    params = adapter + head
    if mix and cfg.mix == "learned":                                    # the peer weights: own lr, no weight decay
        groups.append(dict(params=mix, lr=cfg.mix_lr, weight_decay=0.0))
        params = params + mix
    optimizer = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)
    schedule = CosineSchedule(optimizer, cfg.epochs) if cfg.epochs > 1 else None
    optimizer.zero_grad(set_to_none=True)
    counts = torch.bincount(torch.tensor([y for _, y in hospital.train]), minlength=hospital.num_classes).float()
    counts = counts.clamp_min(1)
    class_weight = ((1.0 / counts) * hospital.num_classes / (1.0 / counts).sum()).to(device)   # mean weight 1

    curves = {k: {} for k in ("accuracy", "balanced_accuracy", "auroc")}

    def log_metrics(epoch):
        for k, v in evaluate(model, stream, hospital, cfg, device).items():
            curves[k][epoch] = v

    log_metrics(0)
    loader = D.train_loader(stream, hospital, cfg)
    losses = []
    for epoch in range(cfg.epochs):
        if epoch > 0 and schedule is not None:
            schedule.step()
        model.train()
        total = seen = 0.0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True).long()
            loss = F.cross_entropy(model(x), y, weight=class_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.clip_grad)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            total += float(loss.detach()) * len(y); seen += len(y)
        losses.append(round(total / seen, 4))
        if epoch + 1 in cfg.eval_epochs or epoch + 1 == cfg.epochs:
            log_metrics(epoch + 1)
        logging.info("%s epoch %2d/%d  loss %.4f%s", hospital.name, epoch + 1, cfg.epochs, losses[-1],
                     f"  test bacc {curves['balanced_accuracy'][epoch + 1]:.2f}" if epoch + 1 in curves["accuracy"] else "")
    model.eval()

    # ---------------------------------------------------------------- 4. Publish
    update = model.update()
    expert, captured = {}, []
    if cfg.publish_mult > 0:
        on_device = {s: (b.to(device), a.to(device)) for s, (b, a) in update.items()}
        cov = second_moments(model, panel, as_factors(on_device), device)   # C_t* at the trained network W0 + U_t
        for site, (b, a) in update.items():
            R = cfg.publish_mult * cfg.rank_of(site[1])
            if b.shape[0] * b.shape[2] <= R:                             # already within the published rank
                expert[site] = (b, a); captured.append(1.0)
                continue
            nb, na, kept = compress(b.to(device), a.to(device), cov[site], R)
            expert[site] = (nb.unsqueeze(0).cpu(), na.unsqueeze(0).cpu()); captured.append(kept)
        del on_device, cov
    else:                                                                # ablation: publish uncompressed
        expert = update
    head_state = {k: v.detach().cpu() for k, v in model.head.state_dict().items()}

    record.update(mix_weights=[round(float(x), 4) for x in model.mix.detach()] if model.mix is not None else [],
                  curves=curves, train_loss=losses, trainable=sum(p.numel() for p in params),
                  publish=dict(rank=f"{cfg.publish_mult}r" if cfg.publish_mult else "uncompressed",
                               stored_rank=max(b.shape[0] * b.shape[2] for b, _ in update.values()),
                               published_rank=max(b.shape[0] * b.shape[2] for b, _ in expert.values()),
                               captured_mean=round(sum(captured) / len(captured), 4) if captured else None,
                               captured_min=round(min(captured), 4) if captured else None),
                  seconds=round(time.perf_counter() - started, 1))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return record, expert, head_state
