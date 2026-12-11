import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from laya.common import build_model
from safetensors.torch import save_file
from transformers import ModernBertConfig

from npu.mapped_checkpoint import load_for_htp


class MappedCheckpointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        config = ModernBertConfig(vocab_size=128, hidden_size=64, num_hidden_layers=1, intermediate_size=128,
                                  num_attention_heads=2, pad_token_id=0, bos_token_id=1, eos_token_id=2)
        config.save_pretrained(self.root / "encoder")
        settings = {"encoder": "local", "head_layers": 1, "temperature": [1, 1.1, 1.2],
                    "temperature_by_options": {"4": 1.3}}
        (self.root / "rl_agent_config.json").write_text(json.dumps(settings))
        with torch.random.fork_rng():
            torch.manual_seed(768)
            model = build_model(settings, encoder_dir=str(self.root / "encoder"))
        self.weights = {name: tensor.half() for name, tensor in model.state_dict().items()}
        self.path = self.root / "model.safetensors"
        tokenizers = patch("transformers.AutoTokenizer.from_pretrained")
        tokenizers.start()
        self.addCleanup(tokenizers.stop)

    def test_only_selected_embedding_rows_need_expansion(self):
        save_file(self.weights, self.path)
        agent = load_for_htp(self.root)
        table = agent.model.encoder.get_input_embeddings()
        self.assertEqual(table.weight.dtype, torch.float16)
        ids = torch.tensor([[3, 127, 4, 0]])
        expected = self.weights["encoder.embeddings.tok_embeddings.weight"].float()
        self.assertTrue(torch.equal(table(ids).float(), expected[ids]))
        for name, tensor in agent.model.state_dict().items():
            if not name.startswith("encoder."):
                self.assertEqual(tensor.dtype, torch.float32)
                self.assertTrue(torch.equal(tensor, self.weights[name].float()))
        self.assertFalse(agent.model.training)
        self.assertEqual(agent.temperature_by_options, {"4": 1.3})

    def test_rejects_malformed_encoder_even_when_unused(self):
        key = next(k for k in self.weights if k.startswith("encoder.layers."))
        self.weights[key] = torch.ones(1)
        save_file(self.weights, self.path)
        with self.assertRaisesRegex(ValueError, "shape|architecture"):
            load_for_htp(self.root)
