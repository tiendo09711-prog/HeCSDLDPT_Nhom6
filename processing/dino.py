"""Suy luận DINOv2 ViT-S/14 với bốn register token."""

import torch
from torch.nn import functional as F

from processing.transformer import (
    check_weights,
    layer_norm,
    mlp,
    patch_embedding,
    self_attention,
    transformer_shapes,
)


def validate_dino(weights):
    shapes = transformer_shapes(384, 14)
    shapes.update(
        pos_embed=(1, 1369, 384), cls_token=(1, 1, 384), reg_token=(1, 4, 384)
    )
    for index in range(12):
        shapes[f"blocks.{index}.ls1.gamma"] = (384,)
        shapes[f"blocks.{index}.ls2.gamma"] = (384,)
    check_weights(weights, shapes)


def add_position_and_tokens(x, weights, trace):
    # Chỉ patch có vị trí: lưới 37×37 → 16×16, Bicubic có khử răng cưa.
    grid = weights["pos_embed"].reshape(1, 37, 37, 384).permute(0, 3, 1, 2)
    grid = F.interpolate(
        grid, size=(16, 16), mode="bicubic", align_corners=False, antialias=True
    )
    position = grid.permute(0, 2, 3, 1).reshape(1, 256, 384)
    cls = weights["cls_token"].expand(x.shape[0], -1, -1)
    registers = weights["reg_token"].expand(x.shape[0], -1, -1)
    tokens = torch.cat((cls, registers, x + position), dim=1)
    if trace is not None:
        trace("position", position)
        trace("cls_token", cls)
        trace("register_tokens", registers)
        trace("tokens", tokens)
    return tokens


def transformer_block(x, weights, index, trace):
    name = f"blocks.{index}"
    normalized = layer_norm(x, weights, name + ".norm1")
    attended = self_attention(normalized, weights, name + ".attn", 6, trace)
    x = x + weights[name + ".ls1.gamma"] * attended
    normalized = layer_norm(x, weights, name + ".norm2")
    return x + weights[name + ".ls2.gamma"] * mlp(normalized, weights, name + ".mlp")


def dino_forward(x, weights, trace=None):
    # B×3×224×224 → B×256×384 → B×261×384.
    if x.ndim != 4 or x.shape[1:] != (3, 224, 224):
        raise ValueError("DINOv2 cần tensor B×3×224×224.")
    x = patch_embedding(x, weights, 14, trace)
    x = add_position_and_tokens(x, weights, trace)
    for index in range(12):
        x = transformer_block(x, weights, index, trace if index == 0 else None)
        if trace is not None:
            trace(f"block_{index}", x)
    x = layer_norm(x, weights, "norm")
    if trace is not None:
        trace("final_norm", x)
    return x[:, 0]  # B×384, sau đó encode_images chuẩn hóa L2.
