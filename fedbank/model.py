"""The model of one hospital: the frozen backbone, the read peers, its own adapter and its head.

In every adapted matrix the network of hospital t is (the Learn step of the paper)

    W_t = W0 + S_t(w) + B A - B^0 A^0,       S_t(w) = sum_k w_k E~_k,

with E~_k the K_t read peers (frozen factors, one summand each), w their K_t trainable weights (shared by all
adapted matrices), B A a rank-r LoRA (rank 3r on the fused qkv) and B^0 A^0 a frozen copy of its initial value, so the
adapter adds exactly zero when training begins. The head h_t is a linear layer over the hospital's own classes.

All parts are passed to the ViT as one stack of low-rank summands, in the order [B A, -B^0 A^0, w_1 E~_1, ...].
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .vit import LORA_OPERATIONS, VisionTransformer


class HospitalModel(nn.Module):
    def __init__(self, backbone: VisionTransformer, cfg, num_classes: int):
        super().__init__()
        self.vit, self.cfg = backbone, cfg
        d = backbone.embed_dim
        shapes = {"qkv": (d, 3 * d), "proj": (d, d), "fc1": (d, 4 * d), "fc2": (4 * d, d)}   # (in, out)
        self.sites = [(layer, op) for layer in range(backbone.depth) for op in LORA_OPERATIONS]
        # the own adapter, allocated as a standard LoRA (A Kaiming-uniform, B = 0); Learn places it before training
        self.adapter = nn.ParameterDict()
        for layer, op in self.sites:
            fan_in, fan_out = shapes[op]
            r = cfg.rank_of(op)
            a = torch.empty(1, r, fan_in)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.adapter[f"A_{op}_{layer}"] = nn.Parameter(a)
            self.adapter[f"B_{op}_{layer}"] = nn.Parameter(torch.zeros(1, fan_out, r))
        device = next(backbone.parameters()).device
        self.adapter.to(device)
        self.head = nn.Linear(d, num_classes).to(device)
        self.initial = {}          # {(layer, op): (B0 (1, out, r), A0 (1, r, in))}, frozen
        self.start = {}            # {(layer, op): (B (K, out, r), A (K, r, in))}: the read peers, frozen
        self.mix = None            # the K peer weights w (a trainable tensor), None without peers

    def train(self, mode: bool = True):
        """The backbone always stays in evaluation mode."""
        super().train(mode)
        self.vit.eval()
        return self

    # ------------------------------------------------------------------ parts
    def adapter_factors(self):
        """[(site, A, B)] of the own adapter, layer-major in the order qkv, proj, fc1, fc2."""
        return [((layer, op), self.adapter[f"A_{op}_{layer}"], self.adapter[f"B_{op}_{layer}"])
                for layer, op in self.sites]

    def trainable_parameters(self):
        """(adapter factors (A then B per matrix), head parameters, [peer weights] or [])."""
        adapter = [x for _, A, B in self.adapter_factors() for x in (A, B)]
        return adapter, list(self.head.parameters()), ([self.mix] if self.mix is not None else [])

    def install_start(self, start, weights):
        """The read peers as frozen summands and their weights w (K,) (a tensor that may require grad)."""
        self.start = {site: (b.detach(), a.detach()) for site, (b, a) in start.items()}
        self.mix = weights

    @torch.no_grad()
    def place_adapter(self, init):
        """Set the adapter to its starting point (B0, A0) and keep the frozen copy B0 A0 (the adapter adds zero)."""
        for site, A, B in self.adapter_factors():
            b0, a0 = init[site]
            A.copy_(a0.unsqueeze(0))
            B.copy_(b0.unsqueeze(0))
            self.initial[site] = (b0.unsqueeze(0).clone(), a0.unsqueeze(0).clone())

    def weighted_start(self):
        """{site: (w_k B~_k stacked (K, out, r), A~_k stacked)}: the start S_t(w) with its current weights (detached)."""
        if self.mix is None:
            return {}
        w = self.mix.detach().view(-1, 1, 1)
        return {s: (w * b, a) for s, (b, a) in self.start.items()}

    # ------------------------------------------------------------------ the network
    def factors(self):
        """The ViT's AB stack of W_t - W0: [B A, -B^0 A^0, w_k E~_k ...] in every adapted matrix."""
        out = {}
        for (layer, op), A, B in self.adapter_factors():
            parts_a, parts_b = [A], [B]
            if (layer, op) in self.initial:
                b0, a0 = self.initial[layer, op]
                parts_a.append(a0); parts_b.append(-b0)
            if (layer, op) in self.start:
                b, a = self.start[layer, op]
                parts_a.append(a); parts_b.append(self.mix.view(-1, 1, 1) * b)
            out.setdefault(layer, {})[op] = dict(A=torch.cat(parts_a, 0), B=torch.cat(parts_b, 0))
        return out

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.vit(x, AB=self.factors())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logits over the hospital's own classes."""
        return self.head(self.features(x))

    @torch.no_grad()
    def update(self):
        """{site: (B (m, out, r), A (m, r, in))}: the trained update U_t = S_t(w) + B A - B^0 A^0 as a stack of summands
        (on the CPU), the input of Publish."""
        start = self.weighted_start()
        out = {}
        for site, A, B in self.adapter_factors():
            bs, as_ = [B.detach()], [A.detach()]
            if site in self.initial:
                b0, a0 = self.initial[site]
                bs.append(-b0); as_.append(a0)
            if site in start:
                bs.append(start[site][0]); as_.append(start[site][1])
            out[site] = (torch.cat(bs, 0).cpu(), torch.cat(as_, 0).cpu())
        return out


def as_factors(update):
    """{(layer, op): (B, A)} -> the ViT's {layer: {op: {"A", "B"}}} format."""
    out = {}
    for (layer, op), (b, a) in update.items():
        out.setdefault(layer, {})[op] = dict(A=a, B=b)
    return out
