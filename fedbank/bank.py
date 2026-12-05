"""The append-only expert bank.

Every hospital publishes one expert once, after its training: {(layer, op): (B (k, out, r), A (k, r, in))}, the
low-rank update of every adapted matrix of the backbone (k = 1 for a compressed expert; an update whose stored rank
already fits the published rank is kept as its summands). The bank lives on disk as ``<dir>/<hospital>.pt``, so a
stream can be resumed and the published experts can be inspected or shared. Heads are never published.
"""
from __future__ import annotations

from pathlib import Path

import torch


class ExpertBank:
    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.experts = {}                                   # hospital name -> expert, in publication order

    def load(self, names):
        """Reload the experts already published by these hospitals (resuming a stream)."""
        for name in names:
            path = self.dir / f"{name}.pt"
            if path.exists():
                self.experts[name] = torch.load(path, map_location="cpu", weights_only=True)

    def publish(self, name: str, expert) -> None:
        if name in self.experts:
            raise ValueError(f"{name} has already published: a published expert never changes")
        tmp = self.dir / f"{name}.pt.tmp"
        torch.save(expert, tmp)
        tmp.replace(self.dir / f"{name}.pt")
        self.experts[name] = expert

    def peers(self, stream, hospital, scope: str = "all"):
        """[(name, expert)] that hospital t reads: every expert published before it joined (scope "all", the method),
        or only those of its own imaging family (scope "family", an ablation), in publication order."""
        earlier = stream.hospitals[:hospital.index]
        return [(h.name, self.experts[h.name]) for h in earlier
                if h.name in self.experts and (scope == "all" or h.family == hospital.family)]
