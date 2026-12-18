# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from swift.dev.model.loader.base import ModelLoader
from swift.dev.model.loader.minicpm import MiniCPMO4_5Loader


class FakeAttention(nn.Module):

    def __init__(self, outputs=2):
        super().__init__()
        self.outputs = outputs

    def forward(self, hidden):
        if self.outputs == 2:
            return hidden + 1, None
        return hidden + 1, {'weights': None}, None


class MiniCPMWhisperEncoderLayer(nn.Module):

    def __init__(self, outputs=2):
        super().__init__()
        self.self_attn = FakeAttention(outputs)

    def forward(self, hidden):
        hidden, attn_weights, past_key_values = self.self_attn(hidden)
        return hidden, attn_weights, past_key_values


def _loader():
    return MiniCPMO4_5Loader(SimpleNamespace(model_dir='/fake/minicpmo45', config=None))


def test_process_model_normalizes_two_item_whisper_attention():
    layer = MiniCPMWhisperEncoderLayer()
    model = SimpleNamespace(apm=nn.ModuleList([layer]))
    loader = _loader()
    with patch.object(ModelLoader, 'process_model', side_effect=lambda value: value):
        assert loader.process_model(model) is model
    hidden, weights, past_key_values = layer(torch.zeros(2))
    assert torch.equal(hidden, torch.ones(2))
    assert weights is None and past_key_values is None
    loader._install_whisper_attention_compat(model)
    hidden, _, past_key_values = layer(torch.zeros(2))
    assert torch.equal(hidden, torch.ones(2))
    assert past_key_values is None


def test_whisper_attention_three_item_output_is_unchanged():
    layer = MiniCPMWhisperEncoderLayer(outputs=3)
    model = SimpleNamespace(apm=nn.ModuleList([layer]))
    MiniCPMO4_5Loader._install_whisper_attention_compat(model)
    hidden, weights, past_key_values = layer(torch.zeros(2))
    assert weights == {'weights': None} and past_key_values is None


def test_whisper_compat_tolerates_missing_apm():
    assert MiniCPMO4_5Loader._install_whisper_attention_compat(SimpleNamespace()) is None
