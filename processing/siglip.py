"""Suy luận nhánh ảnh SigLIP2 ViT-B/16 với attention pooling."""

from processing.transformer import (
    attention,
    check_weights,
    layer_norm,
    linear,
    mlp,
    patch_embedding,
    self_attention,
    transformer_shapes,
)


def validate_siglip(weights):
    shapes = transformer_shapes(768, 16)
    shapes["pos_embed"] = (1, 256, 768)
    shapes["attn_pool.latent"] = (1, 1, 768)
    for name, outputs, inputs in (
        ("q", 768, 768),
        ("kv", 1536, 768),
        ("proj", 768, 768),
        ("mlp.fc1", 3072, 768),
        ("mlp.fc2", 768, 3072),
    ):
        shapes[f"attn_pool.{name}.weight"] = (outputs, inputs)
        shapes[f"attn_pool.{name}.bias"] = (outputs,)
    shapes["attn_pool.norm.weight"] = (768,)
    shapes["attn_pool.norm.bias"] = (768,)
    check_weights(weights, shapes)


def transformer_block(x, weights, index, trace):
    name = f"blocks.{index}"
    normalized = layer_norm(x, weights, name + ".norm1")
    x = x + self_attention(normalized, weights, name + ".attn", 12, trace)
    normalized = layer_norm(x, weights, name + ".norm2")
    return x + mlp(normalized, weights, name + ".mlp")


def attention_pooling(x, weights, trace):
    batch, tokens, _ = x.shape
    # Một truy vấn học sẵn đọc K,V của 256 patch. Attention có dạng B×12×1×256.
    latent = weights["attn_pool.latent"].expand(batch, -1, -1)
    q = linear(latent, weights, "attn_pool.q").reshape(batch, 1, 12, 64).transpose(1, 2)
    kv = linear(x, weights, "attn_pool.kv")
    k, v = kv.reshape(batch, tokens, 2, 12, 64).permute(2, 0, 3, 1, 4)
    if trace is not None:
        trace("pool.latent", latent)
    pooled = attention(q, k, v, trace, "pool")
    pooled = linear(pooled, weights, "attn_pool.proj")
    normalized = layer_norm(pooled, weights, "attn_pool.norm")
    return (pooled + mlp(normalized, weights, "attn_pool.mlp"))[:, 0]


def siglip_forward(x, weights, trace=None):
    # B×3×256×256 → B×256×768.
    if x.ndim != 4 or x.shape[1:] != (3, 256, 256):
        raise ValueError("SigLIP2 cần tensor B×3×256×256.")
    x = patch_embedding(x, weights, 16, trace)
    position = weights["pos_embed"]
    x = x + position
    if trace is not None:
        trace("position", position)
        trace("tokens", x)
    for index in range(12):
        x = transformer_block(x, weights, index, trace if index == 0 else None)
        if trace is not None:
            trace(f"block_{index}", x)
    x = layer_norm(x, weights, "norm")
    if trace is not None:
        trace("final_norm", x)
    return attention_pooling(x, weights, trace)  # B×768, sau đó chuẩn hóa L2.
