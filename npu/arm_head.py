"""Optional Arm FP16 projections in the first layer of Laya's CPU decision head."""
import ctypes
from pathlib import Path
import platform

import torch
from torch.nn import functional as F

from npu.fidelity_runtime import sha256_file


LIBRARY = Path(__file__).resolve().with_name("liblaya_arm_projection.so")
DEPTH = 128


def load_kernel():
    if platform.machine().lower() not in ("aarch64", "arm64") or platform.system() != "Linux":
        raise RuntimeError("The Arm projection experiment needs AArch64 Linux")
    if not LIBRARY.is_file():
        raise FileNotFoundError(f"Build {LIBRARY.name} with npu/build_arm_projection.sh first")
    library = ctypes.CDLL(str(LIBRARY))
    library.laya_arm_available.argtypes = []
    library.laya_arm_available.restype = ctypes.c_int
    if library.laya_arm_available() != 1:
        raise RuntimeError("The Arm projection experiment requires vector FP16 arithmetic")
    kernel = library.laya_arm_project_128
    kernel.restype = ctypes.c_int
    kernel.argtypes = [ctypes.c_size_t] * 3 + [ctypes.c_void_p] * 3 + [ctypes.c_int]
    return kernel


class Projection:
    def __init__(self, weight, bias, kernel):
        self.n, self.k = weight.shape
        if (not 0 < self.n <= 3072 or self.n % 32 or not 0 < self.k <= 3072 or self.k % DEPTH
                or bias is None or bias.shape != (self.n,) or any(
                    t.dtype != torch.float32 or t.device.type != "cpu" for t in (weight, bias))):
            raise ValueError("Unsupported projection shape, bias, device or dtype")
        # Each 32-column panel starts with one bias row. Add it only in the first block.
        packed = torch.zeros(self.k // DEPTH, self.n // 32, DEPTH + 1, 32, dtype=torch.float16, device="cpu")
        packed[0, :, 0] = bias.detach().reshape(-1, 32)
        packed[:, :, 1:] = weight.detach().reshape(self.n // 32, 32, -1, DEPTH).permute(2, 0, 3, 1)
        if not torch.isfinite(packed).all():
            raise ValueError("Projection weights or bias overflowed FP16")
        self.packed = packed
        self.kernel = kernel

    def __call__(self, hidden):
        if (hidden.device.type != "cpu" or hidden.dtype != torch.float32 or hidden.ndim != 3
                or hidden.shape[-1] != self.k or not hidden.numel()):
            raise ValueError("Expected a nonempty FP32 CPU batch with matching feature width")
        source = hidden.half().contiguous()
        output = torch.empty((*source.shape[:-1], self.n), dtype=torch.float32, device="cpu")
        if self.kernel(source.numel() // self.k, self.n, self.k, source.data_ptr(),
                       self.packed.data_ptr(), output.data_ptr(), torch.get_num_threads()):
            raise RuntimeError("Arm projection rejected the input shape or thread count")
        return output


def install_first_layer(layer, kernel):
    attn = layer.self_attn
    if (type(layer) is not torch.nn.TransformerEncoderLayer or not layer.norm_first or layer.training
            or not attn.batch_first or attn.add_zero_attn or attn.bias_k is not None or attn.bias_v is not None
            or attn.in_proj_weight is None):
        raise ValueError("Expected a pre-norm inference Transformer with batch-first attention")
    qkv = Projection(attn.in_proj_weight, attn.in_proj_bias, kernel)
    out, up, down = [Projection(mod.weight, mod.bias, kernel)
                     for mod in (attn.out_proj, layer.linear1, layer.linear2)]
    stats = {"calls": 0, "rows": 0}
    original = layer.forward

    def split(x):
        return x.reshape(*x.shape[:2], attn.num_heads, attn.head_dim).transpose(1, 2)

    def forward(src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        if (layer.training or torch.is_grad_enabled() or src_mask is not None or is_causal
                or src_key_padding_mask is None or src_key_padding_mask.dtype != torch.bool):
            return original(src, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask, is_causal=is_causal)
        q, k, v = qkv(layer.norm1(src)).chunk(3, dim=-1)
        attended = F.scaled_dot_product_attention(split(q), split(k), split(v),
                                                  attn_mask=~src_key_padding_mask[:, None, None, :])
        hidden = src + out(attended.transpose(1, 2).reshape(src.shape))
        result = hidden + down(layer.activation(up(layer.norm2(hidden))))
        if not torch.isfinite(result).all():
            raise RuntimeError("Nonfinite Arm decision layer output")
        stats["calls"] += 1
        stats["rows"] += src.shape[0] * src.shape[1]
        return result

    layer.forward = forward
    return stats


def install(model):
    if model.head is None or len(model.head.layers) != 2:
        raise ValueError("Arm projections need the supported two-layer Laya decision head")
    kernel = load_kernel()
    stats = install_first_layer(model.head.layers[0], kernel)
    return stats, sha256_file(LIBRARY)
