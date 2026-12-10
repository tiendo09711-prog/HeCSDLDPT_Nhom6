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


def transformer_block(transformer_tokens, weights, index, trace):
    name = f"blocks.{index}"
    # Pre-Norm → Attention (12 head) → Residual thứ nhất; không có LayerScale.
    normalized_attention_input = layer_norm(transformer_tokens, weights, name + ".norm1")
    attention_output = self_attention(
        normalized_attention_input, weights, name + ".attn", 12, trace
    )
    attention_residual = transformer_tokens + attention_output
    # Pre-Norm → MLP 768→3072→768 → Residual thứ hai.
    normalized_mlp_input = layer_norm(attention_residual, weights, name + ".norm2")
    mlp_output = mlp(normalized_mlp_input, weights, name + ".mlp", trace)
    output_tokens = attention_residual + mlp_output
    if trace is not None:
        trace("norm1", normalized_attention_input)
        trace("residual1", attention_residual)
        trace("norm2", normalized_mlp_input)
        trace("mlp", mlp_output)
    return output_tokens


def attention_pooling(patch_tokens, weights, trace):
    batch, tokens, _ = patch_tokens.shape
    # Latent B×1×768 tạo Q; 256 patch tạo K,V. Mỗi head có 64 chiều.
    latent_token = weights["attn_pool.latent"].expand(batch, -1, -1)
    query = linear(latent_token, weights, "attn_pool.q")
    query_heads = query.reshape(batch, 1, 12, 64).transpose(1, 2)
    # Ma trận KV gộp [W_K;W_V], tách thành 2×B×12×256×64.
    key_value = linear(patch_tokens, weights, "attn_pool.kv")
    key_heads, value_heads = key_value.reshape(batch, tokens, 2, 12, 64).permute(
        2, 0, 3, 1, 4
    )
    if trace is not None:
        trace("pool.latent", latent_token)
    # Softmax(QKᵀ/√64)V → ghép head B×1×768 → chiếu tuyến tính.
    merged_heads = attention(query_heads, key_heads, value_heads, trace, "pool")
    pooled_tokens = linear(merged_heads, weights, "attn_pool.proj")
    normalized_pool = layer_norm(pooled_tokens, weights, "attn_pool.norm")
    pooled_mlp = mlp(normalized_pool, weights, "attn_pool.mlp", trace)
    # Residual của pooling là đầu ra phép chiếu, đúng checkpoint tham khảo.
    pooled_residual = pooled_tokens + pooled_mlp
    if trace is not None:
        trace("pool.projection", pooled_tokens)
        trace("pool.norm", normalized_pool)
        trace("pool.mlp", pooled_mlp)
        trace("pool.residual", pooled_residual)
    return pooled_residual[:, 0]  # B×768.


def siglip_forward(images, weights, trace=None):
    """B×3×256×256 → B×768; extract_siglip_features chuẩn hóa L2."""
    if images.ndim != 4 or images.shape[1:] != (3, 256, 256):
        raise ValueError("SigLIP2 cần tensor B×3×256×256.")
    # 256 patch 3×16×16=768 → patch token 768 chiều.
    patch_tokens = patch_embedding(images, weights, 16, trace)
    position_embeddings = weights["pos_embed"]
    transformer_tokens = patch_tokens + position_embeddings  # B×256×768.
    if trace is not None:
        trace("position", position_embeddings)
        trace("tokens", transformer_tokens)
    for index in range(12):
        transformer_tokens = transformer_block(
            transformer_tokens, weights, index, trace if index == 0 else None
        )
        if trace is not None:
            trace(f"block_{index}", transformer_tokens)
    normalized_tokens = layer_norm(transformer_tokens, weights, "norm")
    if trace is not None:
        trace("final_norm", normalized_tokens)
    feature_vector = attention_pooling(normalized_tokens, weights, trace)
    return feature_vector
