"""Các phép tính tensor dùng chung cho hai bộ trích đặc trưng."""

import torch


def patch_embedding(images, weights, patch_size, trace):
    # B×3×H×W → B×256×(3p²); patch theo hàng, phần tử theo C,H,W.
    batch, channels, height, width = images.shape
    patches = images.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(
        batch, (height // patch_size) * (width // patch_size), channels * patch_size**2
    )
    # E = P Wᵀ + b: DINO 588→384; SigLIP 768→768.
    weight = weights["patch_embed.proj.weight"]
    bias = weights["patch_embed.proj.bias"]
    patch_tokens = patches @ weight.reshape(weight.shape[0], -1).T + bias
    if trace is not None:
        trace("patches", patches)
        trace("patch_embedding", patch_tokens)
    return patch_tokens


def linear(inputs, weights, name):
    # y = x Wᵀ + b
    return inputs @ weights[name + ".weight"].T + weights[name + ".bias"]


def layer_norm(inputs, weights, name):
    # Mỗi token được chuẩn hóa trên trục đặc trưng với phương sai tổng thể.
    mean = inputs.mean(dim=-1, keepdim=True)
    variance = ((inputs - mean) ** 2).mean(dim=-1, keepdim=True)
    normalized = (inputs - mean) / torch.sqrt(variance + 1e-6)
    return normalized * weights[name + ".weight"] + weights[name + ".bias"]


def softmax(scores):
    # Trừ cực đại để exp không tràn; chuẩn hóa trên trục key cuối cùng.
    shifted_scores = scores - scores.max(dim=-1, keepdim=True).values
    exp_scores = torch.exp(shifted_scores)
    return exp_scores / exp_scores.sum(dim=-1, keepdim=True)


def attention(q, k, v, trace=None, stage="attention"):
    # Q,K,V: B×head×token×64. A = softmax(QKᵀ / √64).
    scores = (q @ k.transpose(-2, -1)) / (q.shape[-1] ** 0.5)
    attention_weights = softmax(scores)
    if trace is not None:
        for name, tensor in (
            ("q", q), ("k", k), ("v", v),
            ("scores", scores), ("weights", attention_weights),
        ):
            trace(stage + "." + name, tensor)
    attention_output = attention_weights @ v
    # B×head×token×64 → B×token×embedding.
    merged_heads = attention_output.transpose(1, 2).flatten(2)
    if trace is not None:
        trace(stage + ".output", merged_heads)
    return merged_heads


def self_attention(transformer_tokens, weights, name, heads, trace):
    batch, tokens, dimension = transformer_tokens.shape
    # [W_Q;W_K;W_V] gộp ba phép Q=XW_Qᵀ+b_Q, K=XW_Kᵀ+b_K, V=XW_Vᵀ+b_V.
    qkv = linear(transformer_tokens, weights, name + ".qkv")
    if trace is not None:
        trace("attention.qkv", qkv)
    # B×N×3D → 3×B×h×N×64; DINO h=6, SigLIP h=12.
    q, k, v = qkv.reshape(batch, tokens, 3, heads, dimension // heads).permute(
        2, 0, 3, 1, 4
    )
    return linear(attention(q, k, v, trace), weights, name + ".proj")


def gelu(inputs):
    # GELU chính xác = 0,5x(1 + erf(x/√2)), không dùng xấp xỉ tanh.
    return 0.5 * inputs * (1 + torch.erf(inputs / (2**0.5)))


def mlp(inputs, weights, name, trace=None):
    # DINO: 384→1536→384; SigLIP (cả pooling): 768→3072→768.
    hidden_projection = linear(inputs, weights, name + ".fc1")
    activated_hidden = gelu(hidden_projection)
    if trace is not None:
        trace(name + ".fc1", hidden_projection)
        trace(name + ".gelu", activated_hidden)
    return linear(activated_hidden, weights, name + ".fc2")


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
