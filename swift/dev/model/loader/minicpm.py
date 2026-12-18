# Copyright (c) ModelScope Contributors. All rights reserved.
from __future__ import annotations

from .base import ModelArch, ModelLoader, register_model
import torch


def _whisper_attention_compat(module, args, output):
    """Append the legacy no-cache third value when Transformers 5 returns a two-item attention tuple."""
    if isinstance(output, tuple) and len(output) == 2:
        return (*output, None)
    return output


def _align_audio_projection_input_dtype(module, args):
    if not args or not torch.is_tensor(args[0]):
        return None
    weight = getattr(getattr(module, 'linear1', None), 'weight', None)
    if weight is None or args[0].dtype == weight.dtype:
        return None
    return (args[0].to(dtype=weight.dtype), *args[1:])


def _align_resampler_input_dtype(module, args):
    if not args or not torch.is_tensor(args[0]):
        return None
    weight = getattr(getattr(module, 'kv_proj', None), 'weight', None)
    if weight is None or args[0].dtype == weight.dtype:
        return None
    return (args[0].to(dtype=weight.dtype), *args[1:])


@register_model
class MiniCPMVLoader(ModelLoader):
    """MiniCPM-V (v1/v2): remote-code ``MiniCPMV``. The resampler is force-aligned to the model dtype,
    the inner ``llm`` handles the real language calls, and the model's slicing helpers are bound onto
    the processor when present."""

    model_type = 'minicpmv'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['MiniCPMV']
    template = 'minicpmv'
    requires = ['timm', 'transformers<4.42']
    tags = ['vision']
    is_multimodal = True
    models = [('OpenBMB/MiniCPM-V', 'openbmb/MiniCPM-V'), ('OpenBMB/MiniCPM-V-2', 'openbmb/MiniCPM-V-2')]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(language_model='llm', aligner='resampler', vision_tower='vpm')

    def build_model(self, model_dir, config, processor, **kwargs):
        model = super().build_model(model_dir, config, processor, **kwargs)
        model.resampler.to(model.dtype)
        self.delegate_to_submodel(model, 'llm', ['generate', 'forward', 'get_input_embeddings'])
        if hasattr(model, 'get_slice_image_placeholder'):
            from types import MethodType

            # MiniCPM-V's image slicing lives on the model; the template reaches it through the
            # processor, so bind the two methods across (needs both objects -> here, not process_model).
            processor.get_slice_image_placeholder = MethodType(model.get_slice_image_placeholder, processor)
            processor.transform = MethodType(model.transform, processor)
        return model


@register_model
class MiniCPMV2_5Loader(MiniCPMVLoader):
    model_type = 'minicpmv2_5'
    template = 'minicpmv2_5'
    requires = ['timm', 'transformers>=4.36']
    models = [('OpenBMB/MiniCPM-Llama3-V-2_5', 'openbmb/MiniCPM-Llama3-V-2_5')]


@register_model
class MiniCPMV2_6Loader(MiniCPMVLoader):
    model_type = 'minicpmv2_6'
    template = 'minicpmv2_6'
    requires = ['timm', 'transformers>=4.36', 'decord']
    tags = ['vision', 'video']
    models = [('OpenBMB/MiniCPM-V-2_6', 'openbmb/MiniCPM-V-2_6')]


@register_model
class MiniCPMV4Loader(MiniCPMVLoader):
    model_type = 'minicpmv4'
    template = 'minicpmv4'
    requires = ['timm', 'transformers>=4.36', 'decord']
    tags = ['vision', 'video']
    models = [('OpenBMB/MiniCPM-V-4', 'openbmb/MiniCPM-V-4')]


@register_model
class MiniCPMV4_5Loader(MiniCPMVLoader):
    model_type = 'minicpmv4_5'
    template = 'minicpmv4_5'
    requires = ['timm', 'transformers>=4.36', 'decord']
    tags = ['vision', 'video']
    models = [('OpenBMB/MiniCPM-V-4_5', 'openbmb/MiniCPM-V-4_5')]


@register_model
class MiniCPMV4_6Loader(ModelLoader):
    """MiniCPM-V-4.6: transformers-native (``MiniCPMV4_6ForConditionalGeneration``, needs >=5.7.0)
    with the standard ``model.language_model`` layout -- no ``delegate_to_submodel`` and no
    processor-method binding. Its LLM's qwen3.5-style linear-attention sequence-parallel forward is
    owned by twinkle's SequenceParallelStrategy; this loader applies no linear-attention patch itself.
    """

    model_type = 'minicpmv4_6'
    model_cls = 'transformers:AutoModelForImageTextToText'
    architectures = ['MiniCPMV4_6ForConditionalGeneration']
    template = 'minicpmv4_6'
    requires = ['transformers>=5.7.0']
    tags = ['vision', 'video']
    is_multimodal = True
    models = [('OpenBMB/MiniCPM-V-4.6', 'openbmb/MiniCPM-V-4.6')]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model'],
            aligner=['model.merger'],
            vision_tower=['model.vision_tower'],
        )


@register_model
class MiniCPMOLoader(MiniCPMVLoader):
    """MiniCPM-o (omni): adds an audio tower and gates TTS/audio init via env vars on the config."""

    model_type = 'minicpmo'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = ['MiniCPMO']
    template = 'minicpmo'
    requires = ['timm', 'transformers>=4.36', 'decord', 'soundfile']
    tags = ['vision', 'video', 'omni', 'audio']
    models = [('OpenBMB/MiniCPM-o-2_6', 'openbmb/MiniCPM-o-2_6')]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(language_model='llm', aligner='resampler', vision_tower=['vpm', 'apm'])

    def process_config(self, config):
        from transformers.utils import strtobool

        from swift.dev.utils import get_env_args

        config.init_tts = strtobool(get_env_args('init_tts', str, 'false'))
        config.init_audio = strtobool(get_env_args('init_audio', str, 'true'))
        return config


@register_model
class MiniCPMO4_5Loader(MiniCPMOLoader):
    """MiniCPM-o-4_5: same remote-code ``MiniCPMO`` class and layout as 2_6, but its own chat template
    (``architectures=[]``; 2_6 owns the class name for reverse-lookup).

    **Not usable on transformers 5.5.** The ``transformers==4.51.3`` / ``minicpmo-utils==1.0.6`` pins
    are deliberate: registering lets id matching resolve and the version check report the real
    conflict; do not widen the pins without evidence of what they guard.
    """

    model_type = 'minicpmo4_5'
    keeps_rope_parameters = True
    architectures = []
    template = 'minicpmo4_5'
    requires = ['timm', 'transformers==4.51.3', 'decord', 'soundfile', 'minicpmo-utils==1.0.6']
    models = [('OpenBMB/MiniCPM-o-4_5', 'openbmb/MiniCPM-o-4_5')]

    def _resolve_load_model_cls(self):
        """Transformers 5 expects composite models to register their tied-weight metadata in ``post_init``.

        The remote ``MiniCPMO.__init__`` builds its children but does not call ``self.post_init()``.
        Wrap only that constructor: ``from_pretrained`` loads checkpoint tensors after construction,
        so any initialization performed by ``post_init`` is overwritten by the checkpoint weights.
        """
        model_cls = super()._resolve_load_model_cls()
        config = getattr(self.model_info, 'config', None)
        if config is None:
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(
                self.model_info.model_dir, trust_remote_code=True, local_files_only=True)
        class_reference = (getattr(config, 'auto_map', None) or {}).get('AutoModelForCausalLM')
        if not class_reference:
            return model_cls
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        remote_cls = get_class_from_dynamic_module(
            class_reference, self.model_info.model_dir, local_files_only=True)
        if getattr(remote_cls, '_swift_minicpmo_post_init', False):
            return model_cls
        original_init = remote_cls.__init__

        def init_with_post_init(model, *args, **kwargs):
            original_init(model, *args, **kwargs)
            if not hasattr(model, 'all_tied_weights_keys'):
                model.post_init()

        init_with_post_init._swift_wrapped_init = original_init
        remote_cls.__init__ = init_with_post_init
        remote_cls._swift_minicpmo_post_init = True
        return model_cls

    def process_model(self, model):
        model = super().process_model(model)
        self._install_whisper_attention_compat(model)
        self._install_resampler_dtype_compat(model)
        self._install_audio_projection_dtype_compat(model)
        return model

    @staticmethod
    def _install_audio_projection_dtype_compat(model):
        projection = getattr(model, 'audio_projection_layer', None)
        if projection is None or getattr(projection, '_swift_audio_projection_dtype_compat', False):
            return
        projection.register_forward_pre_hook(_align_audio_projection_input_dtype)
        projection._swift_audio_projection_dtype_compat = True

    @staticmethod
    def _install_resampler_dtype_compat(model):
        resampler = getattr(model, 'resampler', None)
        if resampler is None or getattr(resampler, '_swift_resampler_dtype_compat', False):
            return
        resampler.register_forward_pre_hook(_align_resampler_input_dtype)
        resampler._swift_resampler_dtype_compat = True

    @staticmethod
    def _install_whisper_attention_compat(model):
        """MiniCPMWhisperEncoderLayer still unpacks three attention outputs; Transformers 5 returns two."""
        apm = getattr(model, 'apm', None)
        if apm is None:
            return
        for layer in apm.modules():
            if type(layer).__name__ != 'MiniCPMWhisperEncoderLayer':
                continue
            attention = getattr(layer, 'self_attn', None)
            if attention is None or getattr(attention, '_swift_whisper_attention_compat', False):
                continue
            attention.register_forward_hook(_whisper_attention_compat)
            attention._swift_whisper_attention_compat = True


# ============================ MiniCPM text families ============================


@register_model
class MiniCPMTextLoader(ModelLoader):
    """MiniCPM dense text (2B/1B); reverse-lookup owner for ``MiniCPMForCausalLM``."""

    model_type = 'minicpm'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['MiniCPMForCausalLM']
    template = 'minicpm'
    requires = ['transformers>=4.36.0']
    models = [
        ('OpenBMB/MiniCPM-2B-sft-fp32', 'openbmb/MiniCPM-2B-sft-fp32'),
        ('OpenBMB/MiniCPM-2B-dpo-fp32', 'openbmb/MiniCPM-2B-dpo-fp32'),
        ('OpenBMB/MiniCPM-1B-sft-bf16', 'openbmb/MiniCPM-1B-sft-bf16'),
    ]


@register_model
class MiniCPMChatMLLoader(MiniCPMTextLoader):
    model_type = 'minicpm_chatml'
    architectures = ['MiniCPMForCausalLM']
    template = 'chatml'
    requires = ['transformers>=4.36']
    models = [
        ('OpenBMB/MiniCPM-2B-128k', 'openbmb/MiniCPM-2B-128k'),
        ('OpenBMB/MiniCPM4-0.5B', 'openbmb/MiniCPM4-0.5B'),
        ('OpenBMB/MiniCPM4-8B', 'openbmb/MiniCPM4-8B'),
    ]


@register_model
class MiniCPMMoeLoader(MiniCPMTextLoader):
    model_type = 'minicpm_moe'
    architectures = ['MiniCPMForCausalLM']
    template = 'minicpm'
    requires = ['transformers>=4.36']
    is_moe = True
    models = [('OpenBMB/MiniCPM-MoE-8x2B', 'openbmb/MiniCPM-MoE-8x2B')]


@register_model
class MiniCPM3Loader(ModelLoader):
    model_type = 'minicpm3'
    model_cls = 'transformers:AutoModelForCausalLM'
    trust_remote_code = True
    architectures = ['MiniCPM3ForCausalLM']
    template = 'chatml'
    requires = ['transformers>=4.36']
    models = [('OpenBMB/MiniCPM3-4B', 'openbmb/MiniCPM3-4B')]


@register_model
class MiniCPM5Loader(ModelLoader):
    """MiniCPM5-1B: a plain in-tree ``LlamaForCausalLM`` checkpoint; an ``architectures=[]`` template
    variant so reverse-lookup for ``LlamaForCausalLM`` still resolves to ``llama``."""

    model_type = 'minicpm5'
    model_cls = 'transformers:AutoModelForCausalLM'
    architectures = []  # template variant of the llama architecture; owner stays `llama`
    template = 'minicpm5'
    requires = ['transformers>=5.6']
    models = [
        ('OpenBMB/MiniCPM5-1B', 'openbmb/MiniCPM5-1B'),
        ('OpenBMB/MiniCPM5-1B-Base', 'openbmb/MiniCPM5-1B-Base'),
        ('OpenBMB/MiniCPM5-1B-SFT', 'openbmb/MiniCPM5-1B-SFT'),
    ]


@register_model
class MiniCPMV4_7Loader(MiniCPMV4_6Loader):
    """MiniCPM-V-4.7: the 4.6 layout on ``MiniCPMV4_7ForConditionalGeneration`` (transformers>=5.18);
    the 35B-A3B checkpoint is MoE, whose sparse block is a ZeRO-3 leaf.

    ``process_model`` applies :class:`~swift.dev.patch.minicpmv4_7.MiniCPMV47MergerLeafPatch`, which
    concatenates the merger's sharded output under ZeRO-3, and the build hooks nest a requested
    experts backend under ``text_config`` for the MoE checkpoint.
    """

    model_type = 'minicpmv4_7'
    architectures = ['MiniCPMV4_7ForConditionalGeneration']
    template = 'minicpmv4_7'
    requires = ['transformers>=5.18.0']
    models = [
        ('OpenBMB/MiniCPM-V-4.7-1B', 'openbmb/MiniCPM-V-4.7-1B'),
        ('OpenBMB/MiniCPM-V-4.7-35B-A3B', 'openbmb/MiniCPM-V-4.7-35B-A3B'),
    ]

    @property
    def model_arch(self) -> ModelArch:
        return ModelArch(
            language_model=['model.language_model'],
            aligner=['model.merger'],
            vision_tower=['model.vision_tower'],
            moe_block=['Qwen3_5MoeSparseMoeBlock'],
        )

    def process_model(self, model):
        model = super().process_model(model)
        from twinkle.patch import apply_patch

        from swift.dev.patch.minicpmv4_7 import MiniCPMV47MergerLeafPatch

        apply_patch(model, MiniCPMV47MergerLeafPatch())
        return model

    def build_model(self, model_dir, config, processor, **kwargs):
        # The MoE checkpoint keeps its experts under the composite config's text tower, so a
        # root-level experts backend never reaches them; nest it the way the checkpoint expects.
        if self.model_info.is_moe_model and kwargs.get('experts_impl') is not None:
            kwargs['experts_impl'] = {'text_config': kwargs['experts_impl']}
        return super().build_model(model_dir, config, processor, **kwargs)

    def build_model_from_config(self, config, processor, **kwargs):
        if self.model_info.is_moe_model and kwargs.get('experts_impl') is not None:
            kwargs['experts_implementation'] = {'text_config': kwargs.pop('experts_impl')}
        return super().build_model_from_config(config, processor, **kwargs)


@register_model
class MiniCPMOcrLoader(MiniCPMV4_6Loader):
    """MiniCPM-OCR: the 4.6 stack with a 4x downsample mode, which the template pins."""

    model_type = 'minicpm_ocr'
    architectures = ['MiniCPMOcrForConditionalGeneration']
    template = 'minicpm_ocr'
    requires = ['transformers>=5.21.0']
    models = [('OpenBMB/MiniCPM-OCR-1.0', 'openbmb/MiniCPM-OCR-1.0')]


@register_model
class MiniCPM5_2BLoader(MiniCPM5Loader):
    """MiniCPM5-2B: the same in-tree ``LlamaForCausalLM`` checkpoint as MiniCPM5-1B, with the 2B chat
    template (history reasoning kept)."""

    model_type = 'minicpm5_2b'
    template = 'minicpm5_2b'
    architectures = []  # template variant of minicpm5; owner stays `llama`
    models = [
        ('OpenBMB/MiniCPM5-2B', 'openbmb/MiniCPM5-2B'),
        ('OpenBMB/MiniCPM5-2B-Base', 'openbmb/MiniCPM5-2B-Base'),
        ('OpenBMB/MiniCPM5-2B-SFT', 'openbmb/MiniCPM5-2B-SFT'),
    ]
