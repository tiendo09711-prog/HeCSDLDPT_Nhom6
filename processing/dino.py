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


def add_position_and_tokens(patch_tokens, weights, trace):
    # Chỉ patch có vị trí: lưới 37×37 → 16×16, Bicubic có khử răng cưa.
    position_grid = weights["pos_embed"].reshape(1, 37, 37, 384).permute(0, 3, 1, 2)
    position_grid = F.interpolate(
        position_grid, size=(16, 16), mode="bicubic", align_corners=False, antialias=True
    )
    position_embeddings = position_grid.permute(0, 2, 3, 1).reshape(1, 256, 384)
    positioned_patch_tokens = patch_tokens + position_embeddings
    cls_token = weights["cls_token"].expand(patch_tokens.shape[0], -1, -1)
    register_tokens = weights["reg_token"].expand(patch_tokens.shape[0], -1, -1)
    # [CLS, REG1..4, PATCH1..256]: B×261×384; CLS/register không cộng vị trí.
    transformer_tokens = torch.cat(
        (cls_token, register_tokens, positioned_patch_tokens), dim=1
    )
    if trace is not None:
        trace("position", position_embeddings)
        trace("positioned_patches", positioned_patch_tokens)
        trace("cls_token", cls_token)
        trace("register_tokens", register_tokens)
        trace("tokens", transformer_tokens)
    return transformer_tokens


def transformer_block(transformer_tokens, weights, index, trace):
    name = f"blocks.{index}"
    # Pre-Norm → Attention → LayerScale → Residual thứ nhất.
    normalized_attention_input = layer_norm(transformer_tokens, weights, name + ".norm1")
    attention_output = self_attention(
        normalized_attention_input, weights, name + ".attn", 6, trace
    )
    scaled_attention = weights[name + ".ls1.gamma"] * attention_output
    attention_residual = transformer_tokens + scaled_attention
    # Pre-Norm → MLP → LayerScale → Residual thứ hai.
    normalized_mlp_input = layer_norm(attention_residual, weights, name + ".norm2")
    mlp_output = mlp(normalized_mlp_input, weights, name + ".mlp", trace)
    scaled_mlp = weights[name + ".ls2.gamma"] * mlp_output
    output_tokens = attention_residual + scaled_mlp
    if trace is not None:
        trace("norm1", normalized_attention_input)
        trace("scaled_attention", scaled_attention)
        trace("residual1", attention_residual)
        trace("norm2", normalized_mlp_input)
        trace("mlp", mlp_output)
        trace("scaled_mlp", scaled_mlp)
    return output_tokens


def dino_forward(images, weights, trace=None):
    """B×3×224×224 → CLS B×384; extract_dino_features chuẩn hóa L2."""
    if images.ndim != 4 or images.shape[1:] != (3, 224, 224):
        raise ValueError("DINOv2 cần tensor B×3×224×224.")
    # 256 patch 3×14×14=588 → phép chiếu 384 chiều.
    patch_tokens = patch_embedding(images, weights, 14, trace)
    transformer_tokens = add_position_and_tokens(patch_tokens, weights, trace)
    for index in range(12):
        transformer_tokens = transformer_block(
            transformer_tokens, weights, index, trace if index == 0 else None
        )
        if trace is not None:
            trace(f"block_{index}", transformer_tokens)
    normalized_tokens = layer_norm(transformer_tokens, weights, "norm")
    feature_vector = normalized_tokens[:, 0]  # Chỉ lấy CLS: B×384.
    if trace is not None:
        trace("final_norm", normalized_tokens)
        trace("cls_vector", feature_vector)
    return feature_vector
