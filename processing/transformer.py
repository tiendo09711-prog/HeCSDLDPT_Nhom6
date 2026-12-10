"""Các phép tính tensor dùng chung cho hai bộ trích đặc trưng."""

import torch
from torch.nn import functional as F


def patch_embedding(x, weights, patch_size, trace):
    # T = P Wᵀ + b. Tích chập stride bằng cạnh patch thực hiện phép chiếu này.
    weight = weights["patch_embed.proj.weight"]
    bias = weights["patch_embed.proj.bias"]
    tokens = F.conv2d(x, weight, bias, stride=patch_size).flatten(2).transpose(1, 2)
    if trace is not None:
        # Patch đi từ trái sang phải, từ trên xuống dưới, rồi trải phẳng C×H×W.
        patches = x.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(x.shape[0], 256, -1)
        trace("patches", patches)
        trace("patch_embedding", tokens)
    return tokens


def linear(x, weights, name):
    # y = x Wᵀ + b
    return F.linear(x, weights[name + ".weight"], weights[name + ".bias"])


def layer_norm(x, weights, name):
    # Mỗi token được chuẩn hóa trên trục đặc trưng với phương sai tổng thể.
    variance, mean = torch.var_mean(x, dim=-1, correction=0, keepdim=True)
    normalized = (x - mean) * torch.rsqrt(variance + 1e-6)
    return normalized * weights[name + ".weight"] + weights[name + ".bias"]


def attention(q, k, v, trace=None, stage="attention"):
    # Q,K,V: B×head×token×64. A = softmax(QKᵀ / √64).
    scores = (q @ k.transpose(-2, -1)) / (q.shape[-1] ** 0.5)
    probabilities = torch.softmax(scores, dim=-1)
    if trace is not None:
        for name, tensor in (("q", q), ("k", k), ("v", v), ("weights", probabilities)):
            trace(stage + "." + name, tensor)
    result = probabilities @ v
    # B×head×token×64 → B×token×embedding.
    return result.transpose(1, 2).flatten(2)


def self_attention(x, weights, name, heads, trace):
    batch, tokens, _ = x.shape
    qkv = linear(x, weights, name + ".qkv")
    q, k, v = qkv.reshape(batch, tokens, 3, heads, 64).permute(2, 0, 3, 1, 4)
    return linear(attention(q, k, v, trace), weights, name + ".proj")


def mlp(x, weights, name):
    # GELU(x) = x Φ(x), với Φ là hàm phân phối chuẩn.
    hidden = F.gelu(linear(x, weights, name + ".fc1"), approximate="none")
    return linear(hidden, weights, name + ".fc2")


def transformer_shapes(dimension, patch_size):
    # Lược đồ các tensor chung trong checkpoint, kể cả mọi bias.
    shapes = {
        "patch_embed.proj.weight": (dimension, 3, patch_size, patch_size),
        "patch_embed.proj.bias": (dimension,),
        "norm.weight": (dimension,),
        "norm.bias": (dimension,),
    }
    inner = 4 * dimension
    block = {
        "norm1.weight": (dimension,),
        "norm1.bias": (dimension,),
        "attn.qkv.weight": (3 * dimension, dimension),
        "attn.qkv.bias": (3 * dimension,),
        "attn.proj.weight": (dimension, dimension),
        "attn.proj.bias": (dimension,),
        "norm2.weight": (dimension,),
        "norm2.bias": (dimension,),
        "mlp.fc1.weight": (inner, dimension),
        "mlp.fc1.bias": (inner,),
        "mlp.fc2.weight": (dimension, inner),
        "mlp.fc2.bias": (dimension,),
    }
    for index in range(12):
        shapes.update({f"blocks.{index}.{key}": shape for key, shape in block.items()})
    return shapes


def check_weights(weights, shapes):
    if weights.keys() != shapes.keys():
        missing = sorted(shapes.keys() - weights.keys())
        extra = sorted(weights.keys() - shapes.keys())
        raise ValueError(f"Tên tensor sai, thiếu {missing}, dư {extra}.")
    for name, tensor in weights.items():
        if tensor.shape != shapes[name] or tensor.dtype != torch.float32:
            raise ValueError(f"Kích thước hoặc kiểu tensor không hợp lệ: {name}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Tensor chứa NaN/Inf: {name}")
