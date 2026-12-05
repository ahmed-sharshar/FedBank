"""Configuration of a FedBank run: the shared recipe and the method's settings (defaults = the paper)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml


@dataclass
class Config:
    # stream
    stream: str = "iamata25"
    manifest: str = "manifests/iamata25"
    task_order: list | None = None       # joining order of the hospitals (None: the order of the manifest)
    budget: int = 10                     # label budget @B: percentage of each class's training images
    small_task_panels: bool = True       # panels of hospitals too small for 128/256/256 images shrink
    # backbone
    backbone: str = "vit_base_patch16_224"
    pretrained: str = "augreg_in21k"
    # FedBank (Sec. 3 of the paper)
    rank: int = 16                       # r: LoRA rank of the own adapter and of a read peer (3r on the fused qkv)
    publish_mult: int = 3                # R = publish_mult x r: rank of a published expert (0: publish uncompressed)
    pool_mult: int = 4                   # Learn: the adapter's r directions are chosen among pool_mult x r candidates
    scope: str = "all"                   # peers a hospital reads: "all" earlier hospitals | "family" (ablation)
    mix: str = "learned"                 # Weigh: "learned" peer weights | "uniform" (fixed at 1/K, ablation)
    head_scale: float = 5.0              # logit scale of the cosine-style head
    # shared training recipe (identical for every compared method)
    epochs: int = 10
    batch_size: int = 128
    min_steps_per_epoch: int = 20        # small hospitals get a smaller batch (at least this many steps per epoch)
    min_batch_size: int = 4
    lr: float = 1e-4                     # adapter learning rate
    head_lr: float = 1e-4
    mix_lr: float = 1e-2                 # learning rate of the peer weights (no weight decay)
    weight_decay: float = 0.01
    clip_grad: float = 100.0
    eval_epochs: tuple = (1, 2, 5, 10)   # test metrics are also recorded after these epochs (and before training)
    # implementation
    replay_paper_numerics: bool = True   # see fedbank.hospital.provisional_adapter: no effect in exact arithmetic,
                                         # needed only to reproduce the paper's runs bit for bit
    seed: int = 1                        # the paper's three runs use seeds 1, 2 and 3
    num_workers: int = 8                 # part of the augmentation random stream: keep 8 to reproduce the paper
    feature_batch_size: int = 128
    panel_batch_size: int = 64

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides) -> "Config":
        values = yaml.safe_load(Path(path).read_text()) or {}
        values.update({k: v for k, v in overrides.items() if v is not None})
        names = {f.name for f in fields(cls)}
        unknown = set(values) - names
        if unknown:
            raise ValueError(f"unknown configuration keys: {sorted(unknown)}")
        if "eval_epochs" in values:
            values["eval_epochs"] = tuple(values["eval_epochs"])
        cfg = cls(**values)
        if cfg.scope not in ("all", "family") or cfg.mix not in ("learned", "uniform"):
            raise ValueError("scope must be 'all' or 'family', mix 'learned' or 'uniform'")
        return cfg

    def rank_of(self, op: str) -> int:
        """LoRA rank of one adapted matrix: 3r for the fused qkv projection, r otherwise."""
        return 3 * self.rank if op == "qkv" else self.rank

    def to_dict(self) -> dict:
        return asdict(self)
