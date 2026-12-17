"""Replay MOSS greedy Qwen3 token steps against a preallocated CUDA cache."""

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


def fits(model, inputs, maximum):
    device = inputs["input_ids"].device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) < (8, 0):
        return False
    text = model.config.text_config
    prefix = inputs["input_ids"].size(1)
    bytes_per_position = 2 * text.num_hidden_layers * text.num_key_value_heads * text.head_dim
    bytes_per_position *= model.lm_head.weight.element_size()
    free, _ = torch.cuda.mem_get_info(device)
    reusable = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    # The dynamic prefill and its preallocated copy briefly coexist.
    return (2 * prefix + maximum) * bytes_per_position + 2**30 <= free + reusable


def generate(model, inputs, maximum, log=None):
    device = inputs["input_ids"].device
    if device.type != "cuda" or len(inputs["input_ids"]) != 1:
        raise ValueError("The CUDA graph decoder takes one whole recording")
    prefix = inputs["input_ids"].size(1)
    prefill = dict(inputs)
    if prefill.get("inputs_embeds") is not None:
        prefill.pop("input_ids")
    first = model(**prefill, use_cache=True, logits_to_keep=1, return_dict=True)
    eos = model.generation_config.eos_token_id
    initial = first.logits[0, -1]
    token = initial.argmax().view(1, 1)
    tokens = [token.item()]
    if tokens[-1] == eos or maximum == 1:
        return torch.tensor(tokens)

    core = model.model.language_model
    capacity = prefix + maximum
    keys, values = [], []
    for layer in first.past_key_values.layers:
        for stored, target in ((layer.keys, keys), (layer.values, values)):
            cache = stored.new_empty((capacity, stored.size(1), stored.size(-1)))
            cache[:prefix].copy_(stored[0].transpose(0, 1))
            target.append(cache)
    del first
    position = torch.tensor([prefix], device=device)
    q_offsets = torch.tensor([0, 1], device=device, dtype=torch.int32)
    k_offsets = torch.tensor([0, capacity], device=device, dtype=torch.int32)

    def step():
        hidden = core.embed_tokens(token)
        cos, sin = core.rotary_emb(hidden, position.view(1, 1))
        used = (position + 1).to(torch.int32)
        for layer, key, value in zip(core.layers, keys, values, strict=True):
            attn = layer.self_attn
            x = layer.input_layernorm(hidden)
            shape = (1, 1, -1, attn.head_dim)
            q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
            v = attn.v_proj(x).view(1, -1, attn.head_dim)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            key.index_copy_(0, position, k[0].transpose(0, 1))
            value.index_copy_(0, position, v)
            attended = torch.ops.aten._flash_attention_forward(
                q[0].transpose(0, 1),
                key,
                value,
                q_offsets,
                k_offsets,
                1,
                capacity,
                0.0,
                False,
                False,
                scale=attn.scaling,
                seqused_k=used,
            )[0]
            hidden = hidden + attn.o_proj(attended.reshape(1, 1, -1))
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        normalized = core.norm(hidden)
        logits = model.lm_head(normalized)
        best = logits.argmax(dim=-1)
        return best

    warmup = torch.cuda.Stream(device=device)
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        step()
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        token.copy_(step())
        position.add_(1)
    token.fill_(tokens[0])
    position.fill_(prefix)
    for i in range(1, maximum):
        graph.replay()
        next_token = token.item()
        tokens.append(next_token)
        if log and (i + 1) % 2048 == 0:
            log(i + 1)
        if tokens[-1] == eos:
            break
    return torch.tensor(tokens)
