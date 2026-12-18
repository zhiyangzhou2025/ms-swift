# Copyright (c) ModelScope Contributors. All rights reserved.
from unittest.mock import patch

import transformers.cache_utils as cache_utils

from swift.dev.model.loader.base import ModelLoader


def _assert_unbounded_contract(cache_cls):
    cache = cache_cls()
    assert cache.get_max_length() is None
    if hasattr(cache, 'get_max_cache_shape'):
        assert cache.get_max_cache_shape() is None


def test_dynamic_cache_compat_is_idempotent_on_current_transformers():
    from transformers.cache_utils import DynamicCache

    ModelLoader.compat_dynamic_cache_legacy()
    ModelLoader.compat_dynamic_cache_legacy()
    if hasattr(DynamicCache, 'get_max_cache_shape'):
        _assert_unbounded_contract(DynamicCache)
        assert getattr(DynamicCache.get_max_cache_shape, '_swift_unbounded_none', False)
    else:
        assert DynamicCache().get_max_length() is None
    assert getattr(DynamicCache.get_max_length, '_swift_unbounded_none', False)


def test_dynamic_cache_compat_legacy_accessor_only():
    class LegacyDynamicCache:

        def get_max_length(self, *args, **kwargs):
            return -1

    with patch.object(cache_utils, 'DynamicCache', LegacyDynamicCache):
        ModelLoader.compat_dynamic_cache_legacy()
        original = LegacyDynamicCache.get_max_length
        ModelLoader.compat_dynamic_cache_legacy()
        assert LegacyDynamicCache.get_max_length is original
        _assert_unbounded_contract(LegacyDynamicCache)


def test_dynamic_cache_compat_aliases_shape_accessor():
    class CurrentDynamicCache:

        def get_max_cache_shape(self, *args, **kwargs):
            return -1

    with patch.object(cache_utils, 'DynamicCache', CurrentDynamicCache):
        ModelLoader.compat_dynamic_cache_legacy()
        ModelLoader.compat_dynamic_cache_legacy()
        assert CurrentDynamicCache.get_max_length is CurrentDynamicCache.get_max_cache_shape
        _assert_unbounded_contract(CurrentDynamicCache)


def test_dynamic_cache_compat_preserves_finite_capacity():
    class FiniteDynamicCache:

        def get_max_cache_shape(self, *args, **kwargs):
            return 128

    with patch.object(cache_utils, 'DynamicCache', FiniteDynamicCache):
        ModelLoader.compat_dynamic_cache_legacy()
        assert FiniteDynamicCache().get_max_length() == 128
        assert FiniteDynamicCache().get_max_cache_shape() == 128
