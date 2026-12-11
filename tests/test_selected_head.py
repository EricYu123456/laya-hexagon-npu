import unittest
from types import SimpleNamespace

import torch

from laya.common import DecisionModel
from npu.selected_head import install_selected_head


class TestEncoder(torch.nn.Module):
    config = SimpleNamespace(hidden_size=64)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=input_ids)


class SelectedHeadTests(unittest.TestCase):
    def test_upstream_decision_and_action_logits_with_padding_and_one_option(self):
        with torch.random.fork_rng():
            torch.manual_seed(872)
            model = DecisionModel(TestEncoder(), head_layers=2).eval()
            hidden = torch.randn(2, 23, 64)
            mask = torch.ones(2, 23, dtype=torch.long)
            mask[1, 16:] = 0
            types = torch.tensor([0, 2])
            for positions in (torch.tensor([[2, 6, 9], [3, 7, -1]]), torch.tensor([[4], [2]])):
                with self.subTest(markers=positions.shape[1]), torch.inference_mode():
                    valid = positions >= 0
                    # Each subtest gets a fresh model with identical weights.
                    copy = DecisionModel(TestEncoder(), head_layers=2).eval()
                    copy.load_state_dict(model.state_dict())
                    expected = model(hidden, mask, positions, valid, types)
                    stats = install_selected_head(copy)
                    actual = copy(hidden, mask, positions, valid, types)
                    for reference, candidate in zip(expected, actual):
                        torch.testing.assert_close(candidate, reference, rtol=2e-5, atol=2e-6)
                    self.assertEqual(stats["calls"], 1)
                    self.assertEqual(stats["selected_query_rows"], 2 * (1 + positions.shape[1]))
                    self.assertEqual(stats["full_query_rows"], 46)
                    # A direct invocation of the final layer still returns every row.
                    padding = ~mask.bool()
                    reference = model.head.layers[-1](hidden, src_key_padding_mask=padding)
                    candidate = copy.head.layers[-1](hidden, src_key_padding_mask=padding)
                    torch.testing.assert_close(candidate, reference)
                    self.assertEqual(stats["calls"], 1)
