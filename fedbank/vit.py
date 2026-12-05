"""Frozen Vision Transformer whose linear layers accept externally supplied low-rank updates.

The backbone is the pre-trained ViT-B/16 (AugReg, ImageNet-21k) from timm. Its weights W0 are never trained. Every
update of FedBank (a published expert, a read peer, the hospital's own adapter) is a low-rank update of the four
matrices of each block (attention ``qkv`` and ``proj``, MLP ``fc1`` and ``fc2``). Instead of storing LoRA parameters
inside the layers, the forward pass receives them as an ``AB`` dictionary

    AB[layer][op] = {"A": (m, rank, in_features), "B": (m, out_features, rank)}

and each adapted linear layer computes ``W0 x + sum_m B_m A_m x``. Stacking the ``m`` summands lets one forward pass
apply a network made of several parts: the own adapter B A, its frozen initial copy -B^0 A^0 and the weighted read
peers w_k E~_k (the network of the Learn step).

Adapted from the ViT of Mammoth (https://github.com/aimagelab/mammoth, MIT) and timm (Apache-2.0).
"""
from __future__ import annotations

import logging
from functools import partial
from typing import Mapping

import torch
import torch.nn.functional as F
from timm.layers import PatchEmbed
from torch import nn

#: The four adapted matrices of every transformer block.
LORA_OPERATIONS = ("qkv", "proj", "fc1", "fc2")


class LoRALinear(nn.Linear):
    """A frozen linear layer that adds the sum of externally supplied low-rank updates ``B_m A_m``."""

    def forward(self, x: torch.Tensor, AB: Mapping[str, torch.Tensor] | None = None) -> torch.Tensor:
        result = F.linear(x, self.weight, self.bias)
        if AB is None:
            return result
        A, B = AB["A"], AB["B"]                      # (m, rank, in), (m, out, rank)
        flat = x.reshape(-1, x.shape[-1])
        # (m, rank, n) -> (m, out, n) -> summed over the m summands -> (n, out)
        update = torch.matmul(B, torch.matmul(A, flat.transpose(0, 1))).sum(dim=0).transpose(0, 1)
        return result + update.reshape(*x.shape[:-1], self.out_features)


class Attention(nn.Module):
    """Multi-head self-attention with low-rank updates on the fused ``qkv`` and the output ``proj``."""

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = LoRALinear(dim, dim * 3, bias=qkv_bias)
        self.proj = LoRALinear(dim, dim)

    def forward(self, x: torch.Tensor, AB: Mapping[str, Mapping] | None = None) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x, None if AB is None else AB.get("qkv"))
        q, k, v = qkv.reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        x = x.transpose(1, 2).reshape(b, n, c)
        return self.proj(x, None if AB is None else AB.get("proj"))


class Mlp(nn.Module):
    """Two-layer MLP with low-rank updates on ``fc1`` and ``fc2``."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = LoRALinear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = LoRALinear(hidden, dim)

    def forward(self, x: torch.Tensor, AB: Mapping[str, Mapping] | None = None) -> torch.Tensor:
        x = self.act(self.fc1(x, None if AB is None else AB.get("fc1")))
        return self.fc2(x, None if AB is None else AB.get("fc2"))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, norm_layer) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor, AB: Mapping[str, Mapping] | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), AB)
        return x + self.mlp(self.norm2(x), AB)


class VisionTransformer(nn.Module):
    """ViT with class-token pooling; ``forward`` returns the class-token feature f_Delta(x) (no classifier)."""

    def __init__(self, *, img_size=224, patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0) -> None:
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.embed_dim, self.depth = embed_dim, depth
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=3, embed_dim=embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches + 1, embed_dim))
        self.blocks = nn.Sequential(*[Block(embed_dim, num_heads, mlp_ratio, norm_layer) for _ in range(depth)])
        self.norm = norm_layer(embed_dim)

    def forward(self, x: torch.Tensor, AB: Mapping[int, Mapping] | None = None) -> torch.Tensor:
        """Class-token feature of the network with weights W0 + (the updates in AB); AB=None is the backbone."""
        AB = AB or {}
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1) + self.pos_embed
        for index, block in enumerate(self.blocks):
            x = block(x, AB.get(index))
        return self.norm(x)[:, 0]

    def adapted_layers(self):
        """{(layer, op): LoRALinear} for every adapted matrix, in a fixed order."""
        return {(layer, op): module for layer, block in enumerate(self.blocks)
                for op, module in (("qkv", block.attn.qkv), ("proj", block.attn.proj),
                                   ("fc1", block.mlp.fc1), ("fc2", block.mlp.fc2))}


ARCHITECTURES = {   # name -> (embed_dim, depth, num_heads)
    "vit_small_patch16_224": (384, 12, 6),
    "vit_base_patch16_224": (768, 12, 12),
    "vit_large_patch16_224": (1024, 24, 16),
}


def build_backbone(name: str = "vit_base_patch16_224", pretrained: str = "augreg_in21k") -> VisionTransformer:
    """The frozen pre-trained backbone W0 (weights from the timm hub, e.g. ``vit_base_patch16_224.augreg_in21k``)."""
    import timm

    embed_dim, depth, num_heads = ARCHITECTURES[name]
    model = VisionTransformer(embed_dim=embed_dim, depth=depth, num_heads=num_heads)
    variant = f"{name}.{pretrained}"
    logging.info("Loading the frozen pre-trained backbone %s", variant)
    reference = timm.create_model(variant, pretrained=True, num_classes=0)
    state = {k: v for k, v in reference.state_dict().items() if not k.startswith("head.")}
    model.load_state_dict(state, strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model.eval()
