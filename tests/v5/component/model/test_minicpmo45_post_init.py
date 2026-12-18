# Copyright (c) ModelScope Contributors. All rights reserved.
from types import SimpleNamespace
from unittest.mock import patch

import transformers.dynamic_module_utils as dynamic_module_utils

from swift.dev.model.loader.base import ModelLoader
from swift.dev.model.loader.minicpm import MiniCPMO4_5Loader


def _loader(config):
    info = SimpleNamespace(model_dir='/fake/minicpmo45', config=config)
    return MiniCPMO4_5Loader(info)


def test_remote_model_is_patched_once_and_gets_post_init():
    class FakeMiniCPMO:
        calls = 0

        def __init__(self, config=None):
            self.config = config

        def post_init(self):
            type(self).calls += 1
            self.all_tied_weights_keys = {}

    config = SimpleNamespace(auto_map={'AutoModelForCausalLM': 'modeling.FakeMiniCPMO'})
    loader = _loader(config)
    with patch.object(ModelLoader, '_resolve_load_model_cls', return_value=object()), patch.object(
            dynamic_module_utils, 'get_class_from_dynamic_module', return_value=FakeMiniCPMO):
        sentinel = loader._resolve_load_model_cls()
        assert loader._resolve_load_model_cls() is sentinel
        FakeMiniCPMO()
    assert FakeMiniCPMO.calls == 1


def test_existing_tied_weights_metadata_does_not_call_post_init_again():
    class AlreadyInitialized:
        def __init__(self):
            self.all_tied_weights_keys = {'lm_head.weight': 'emb.weight'}

        def post_init(self):
            raise AssertionError('post_init should not be called twice')

    config = SimpleNamespace(auto_map={'AutoModelForCausalLM': 'modeling.AlreadyInitialized'})
    loader = _loader(config)
    with patch.object(ModelLoader, '_resolve_load_model_cls', return_value=object()), patch.object(
            dynamic_module_utils, 'get_class_from_dynamic_module', return_value=AlreadyInitialized):
        loader._resolve_load_model_cls()
        model = AlreadyInitialized()
    assert model.all_tied_weights_keys == {'lm_head.weight': 'emb.weight'}
