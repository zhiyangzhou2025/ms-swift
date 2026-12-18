# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from swift.dev.model.loader.base import ModelLoader
from swift.dev.model.loader.minicpm import MiniCPMO4_5Loader, _align_audio_projection_input_dtype


class FakeAudioProjection(nn.Module):

    def __init__(self, dtype):
        super().__init__()
        self.linear1 = nn.Linear(4, 3, dtype=dtype)

    def forward(self, x):
        return self.linear1(x)


def test_process_model_aligns_audio_projection_input_to_weight_dtype():
    projection = FakeAudioProjection(torch.bfloat16)
    model = SimpleNamespace(audio_projection_layer=projection)
    loader = MiniCPMO4_5Loader(SimpleNamespace(model_dir='/fake/minicpmo45', config=None))
    with patch.object(ModelLoader, 'process_model', side_effect=lambda value: value):
        assert loader.process_model(model) is model
    assert projection(torch.ones(2, 4)).dtype == torch.bfloat16
    MiniCPMO4_5Loader._install_audio_projection_dtype_compat(model)
    assert projection(torch.ones(2, 4)).dtype == torch.bfloat16


def test_audio_projection_dtype_hook_is_noop_for_matching_dtype():
    module = FakeAudioProjection(torch.float32)
    x = torch.ones(2, 4)
    assert _align_audio_projection_input_dtype(module, (x, )) is None
    assert _align_audio_projection_input_dtype(module, ()) is None


def test_audio_projection_compat_tolerates_missing_module():
    assert MiniCPMO4_5Loader._install_audio_projection_dtype_compat(SimpleNamespace()) is None
