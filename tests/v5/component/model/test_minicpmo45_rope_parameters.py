# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace

from swift.dev.model.loader.minicpm import MiniCPMO4_5Loader


def test_minicpmo45_keeps_native_qwen3_rope_parameters():
    config = SimpleNamespace(
        auto_map={'AutoModelForCausalLM': 'modeling.MiniCPMO'},
        rope_scaling={'rope_type': 'default', 'rope_theta': 1000000.0},
        rope_theta=1000000.0,
        rope_parameters=None,
    )
    assert MiniCPMO4_5Loader.keeps_rope_parameters is True
    MiniCPMO4_5Loader._compat_rope_scaling(config, remote_code=True)
    assert config.rope_scaling == {'rope_type': 'default', 'rope_theta': 1000000.0}
