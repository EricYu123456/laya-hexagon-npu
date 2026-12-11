"""Compute only the final CPU Transformer queries consumed by Laya's decision heads."""
from contextvars import ContextVar
from pathlib import Path

import torch

from npu.fidelity_runtime import sha256_file


LAYA_COMMON_SHA256 = "f231d42fcec84da203222fcaa89c083b22776e00341e66e118183d754e1dcabf"


def install_selected_head(model):
    """Optimize the pinned inference path while preserving upstream scoring and formatting."""
    from laya import common

    if (type(model) is not common.DecisionModel or sha256_file(Path(common.__file__)) != LAYA_COMMON_SHA256
            or model.head is None or not len(model.head.layers)):
        raise ValueError("Selected queries require the supported upstream Laya DecisionModel and decision head")
    layer = model.head.layers[-1]
    if (type(layer) is not torch.nn.TransformerEncoderLayer or not layer.norm_first
            or not layer.self_attn.batch_first
            or any(p.device.type != "cpu" or p.dtype != torch.float32 for p in layer.parameters())):
        raise ValueError("Selected queries require a batch-first, pre-norm FP32 CPU Transformer layer")

    markers = ContextVar("laya_decision_markers", default=None)
    original_predict = model.forward
    original_layer = layer.forward
    stats = {"calls": 0, "full_query_rows": 0, "selected_query_rows": 0}

    def predict(input_ids, attention_mask, marker_pos, marker_mask, qtype, detach_encoder=False):
        token = markers.set(marker_pos if not model.training and not torch.is_grad_enabled() else None)
        try:
            return original_predict(input_ids, attention_mask, marker_pos, marker_mask, qtype, detach_encoder)
        finally:
            markers.reset(token)

    def last_layer(src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        marker_pos = markers.get()
        if (marker_pos is None or layer.training or src_mask is not None or is_causal
                or src_key_padding_mask is None or src_key_padding_mask.dtype != torch.bool
                or bool(src_key_padding_mask.all(dim=1).any())):
            return original_layer(src, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask, is_causal=is_causal)
        positions = torch.cat([torch.zeros_like(marker_pos[:, :1]), marker_pos.clamp_min(0)], dim=1)
        if positions.shape[1] >= src.shape[1]:
            return original_layer(src, src_key_padding_mask=src_key_padding_mask)
        gather = positions[:, :, None].expand(-1, -1, src.shape[-1])
        normalized = layer.norm1(src)
        queries = torch.gather(normalized, 1, gather)
        attended, _ = layer.self_attn(queries, normalized, normalized, key_padding_mask=src_key_padding_mask,
                                      need_weights=False, is_causal=False)
        selected = torch.gather(src, 1, gather) + layer.dropout1(attended)
        ff = layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(selected)))))
        selected = selected + layer.dropout2(ff)
        stats["calls"] += 1
        stats["full_query_rows"] += src.shape[0] * src.shape[1]
        stats["selected_query_rows"] += positions.numel()
        # The pinned caller reads only CLS and markers. Restore their original
        # indices so its scoring, one-option handling, and action logic run intact.
        return torch.zeros_like(src).scatter_(1, gather, selected)

    model.forward = predict
    layer.forward = last_layer
    return stats
