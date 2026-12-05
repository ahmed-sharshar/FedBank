"""The head of the shared recipe: one held-out line-searched gradient step from zero, then a cosine-style scale.

From W = 0, b = 0, the gradient of the cross-entropy is minus the centred class means of the features, so one step
gives a prototype head. The step is computed on every second panel image and its size is chosen on the others
(a held-out line search over a fixed grid, no closed-form solve). After the adapter is placed, every class vector is
normalised and the logits are set to ``head_scale`` times a cosine-like score (features divided by their mean norm
over the hospital's training images). Every compared method uses the same head.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import data as D

HEAD_GRID = tuple(10 ** (k / 5) for k in range(-25, 21))      # step sizes 1e-5 .. 1e4


@torch.no_grad()
def gradient_step_head(model, panel, device, grid=HEAD_GRID):
    """Set the head to one gradient step from zero on the panel at the current network; returns the step size."""
    model.eval()
    feats, ys = [], []
    for x, y in panel:
        feats.append(model.features(x.to(device, non_blocking=True)).float()); ys.append(y.to(device).long())
    f, y = torch.cat(feats), torch.cat(ys)
    fit, held = torch.arange(0, len(y), 2, device=device), torch.arange(1, len(y), 2, device=device)
    w, b = torch.zeros_like(model.head.weight), torch.zeros_like(model.head.bias)
    p = F.softmax(f[fit] @ w.T + b, 1) - F.one_hot(y[fit], w.shape[0]).float()
    gw, gb = p.T @ f[fit] / len(fit), p.mean(0)          # gradient on one half, step size on the other half
    losses = {eta: F.cross_entropy(f[held] @ (w - eta * gw).T + (b - eta * gb), y[held]).item() for eta in grid}
    eta = min(losses, key=losses.get)
    model.head.weight.copy_(w - eta * gw); model.head.bias.copy_(b - eta * gb)
    return eta


@torch.no_grad()
def scale_head(model, stream, hospital, cfg, device):
    """Unit class vectors and logits = head_scale x (w_c^T f) / mean ||f|| over the hospital's training images."""
    model.eval()
    factors = model.factors()
    feats = torch.cat([model.vit(x.to(device, non_blocking=True), AB=factors).float()
                       for x, _ in D.feature_loader(stream, hospital, hospital.train, cfg, cfg.feature_batch_size)])
    w, b = model.head.weight, model.head.bias
    norms = w.norm(dim=1).clamp_min(1e-12)
    mean_norm = feats.norm(dim=1).mean()
    w.copy_(cfg.head_scale * w / norms[:, None] / mean_norm)
    b.copy_(cfg.head_scale * b / norms)
