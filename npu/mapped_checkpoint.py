"""Load the pinned CPU portion of a local Laya checkpoint for strict HTP inference."""

import json
from pathlib import Path
import warnings

import torch
from safetensors.torch import load_file

from npu.fidelity_runtime import LAYA_COMMON_SHA256, sha256_file

LAYA_AGENT_SHA256 = "128567096446c5d39af8e4a3a7c4dd9e32a134a1b099ce5a5eed383beeff1b89"


def load_for_htp(model_dir):
    """Validate every weight but avoid expanding the unused encoder to FP32.

    The returned agent must have its encoder replaced before inference.
    Only the token table and CPU decision layers are materialized for use.
    """
    from laya import agent as upstream, common
    from transformers import AutoConfig, AutoTokenizer, ModernBertModel

    if sha256_file(upstream.__file__) != LAYA_AGENT_SHA256 or sha256_file(common.__file__) != LAYA_COMMON_SHA256:
        raise ValueError("Mapped checkpoints require the supported upstream Laya agent and model sources")
    root = Path(model_dir).resolve()
    config = AutoConfig.from_pretrained(root / "encoder", local_files_only=True)
    if config.model_type != "modernbert":
        raise ValueError("Mapped checkpoints require a local ModernBERT encoder")
    agent = upstream.Agent.__new__(upstream.Agent)
    agent.cfg = json.loads((root / "rl_agent_config.json").read_text(encoding="utf-8"))
    agent.device = torch.device("cpu")
    agent.dtype = torch.float32
    upstream._fix_tokenizer_config(str(root))
    agent.tok = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)

    # Build a shape-only model. Keep the original strict key/shape checks and
    # attach the memory-mapped tensors directly to their matching parameters.
    with torch.device("meta"):
        model = common.build_model(agent.cfg, encoder_dir=str(root / "encoder"))
    if not isinstance(model.encoder, ModernBertModel):
        raise ValueError("Unexpected encoder class for a mapped checkpoint")
    weights = load_file(str(root / "model.safetensors"), device="cpu")
    upstream._verify_compatibility(model, agent.cfg, weights, str(root))
    for name, template in model.state_dict().items():
        if not name.startswith("encoder.") and name in weights:
            weights[name] = weights[name].to(template.dtype)
    model.load_state_dict(weights, strict=True, assign=True)
    embedding = model.encoder.get_input_embeddings()
    if (not isinstance(embedding, torch.nn.Embedding) or embedding.max_norm is not None
            or embedding.weight.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError("Unsupported embedding table for a mapped checkpoint")
    model.encoder.config.reference_compile = False
    agent.model = model.eval()
    agent.temperature_raw = agent.cfg.get("temperature", [1.0, 1.0, 1.0])
    agent.temperature_by_options_raw = agent.cfg.get("temperature_by_options", {})
    agent.temperature = [common.clamp_temperature(t) for t in agent.temperature_raw]
    agent.temperature_by_options = {key: common.clamp_temperature(t)
                                    for key, t in agent.temperature_by_options_raw.items()}
    if any(float(t) != common.clamp_temperature(t)
           for t in [*agent.temperature_raw, *agent.temperature_by_options_raw.values()]):
        warnings.warn(f"Clamping checkpoint temperatures to [{common.TEMP_MIN}, {common.TEMP_MAX}]. "
                      "Confidence in affected buckets is uncalibrated.", RuntimeWarning, stacklevel=2)
    return agent
