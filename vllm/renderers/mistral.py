# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

from mistral_common.tokens.tokenizers.instruct import InstructTokenizerV15

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.renderers.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.tokenizers.mistral import MistralTokenizer
from vllm.utils.async_utils import make_async

from .base import BaseRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams

logger = init_logger(__name__)

_MISTRAL5_ARCHITECTURES = frozenset(
    {"Mistral5ForCausalLM", "Mistral5ForConditionalGeneration"}
)


class _NoModelSettingsInstructTokenizerV15(InstructTokenizerV15):
    def _encode_settings(self, settings) -> list[int]:
        return []

    # NemoChonk accepts `[/INST]` as the turn terminator but not the `[INST]`
    # opener: token-id probes showed the 15-id emission `[1, <user>, 4]`
    # engages the model while the 16-id form with the leading id 3 does not
    # (gate ledger ISS-10, tickets 16/19). Strip the opener when present.
    def encode_user_message(self, *args, **kwargs):
        tokens, image, audio = super().encode_user_message(*args, **kwargs)
        if tokens and tokens[0] == 3:
            tokens = tokens[1:]
        return tokens, image, audio


def drop_model_settings(model_config, tokenizer: MistralTokenizer) -> bool:
    """Stop the v15 chat template from emitting `[MODEL_SETTINGS]`.

    Mistral 5's template opens every prompt with the model-settings block. On
    the nemochonk checkpoint that block makes the model ignore the user turn;
    the same prompt without the block is answered correctly. The block is
    the only carrier of `reasoning_effort` and JSON-schema settings, so a
    request cannot set them on this model.

    mistral-common offers no setting for this: its tokenizer-owned settings
    builder rejects an empty setting, so the instruct tokenizer's class is
    swapped for one that encodes none.
    """
    hf_config = getattr(model_config, "hf_config", None)
    architectures = getattr(hf_config, "architectures", None) or ()
    if not _MISTRAL5_ARCHITECTURES.intersection(architectures):
        return False

    instruct = tokenizer.mistral.instruct_tokenizer
    if not isinstance(instruct, InstructTokenizerV15):
        return False

    # Overrides a private method of mistral-common's `InstructTokenizerV15`.
    instruct.__class__ = _NoModelSettingsInstructTokenizerV15
    return True


def safe_apply_chat_template(
    tokenizer: MistralTokenizer,
    messages: list[ChatCompletionMessageParam],
    **kwargs,
) -> str | list[int]:
    from mistral_common.exceptions import MistralCommonException

    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    # mistral-common uses assert statements to stop processing of input
    # if input does not comply with the expected format.
    # We convert those assertion errors to ValueErrors so they can be
    # properly caught in the preprocessing_input step
    except (AssertionError, MistralCommonException) as e:
        raise ValueError(str(e)) from e

    # External library exceptions can sometimes occur despite the framework's
    # internal exception management capabilities.
    except Exception as e:
        # Log and report any library-related exceptions for further
        # investigation.
        logger.exception(
            "An error occurred in `mistral_common` while applying chat template"
        )
        raise ValueError(str(e)) from e


def _get_chat_template_kwargs(params: ChatParams) -> dict[str, Any]:
    kwargs = params.get_apply_chat_template_kwargs()
    if params.response_format is not None:
        rf = params.response_format.model_dump(
            mode="json", by_alias=True, exclude_none=True
        )
        # mistral-common only accepts JSON objects and JSON schemas.
        if rf["type"] == "json_object" or "schema" in rf.get("json_schema", {}):
            kwargs["response_format"] = rf
    return kwargs


class MistralRenderer(BaseRenderer[MistralTokenizer]):
    def __init__(
        self,
        config: VllmConfig,
        tokenizer: MistralTokenizer | None,
    ) -> None:
        super().__init__(config, tokenizer)

        self._model_settings_dropped = tokenizer is not None and drop_model_settings(
            self.model_config, tokenizer
        )
        self._apply_chat_template_async = make_async(
            safe_apply_chat_template, executor=self._executor
        )

    def _template_kwargs(self, params: ChatParams) -> dict[str, Any]:
        kwargs = _get_chat_template_kwargs(params)
        if self._model_settings_dropped and (
            params.chat_template_kwargs.get("reasoning_effort") is not None
            or "response_format" in kwargs
        ):
            logger.warning_once(
                "This model's chat template has no model-settings block, "
                "so reasoning_effort and JSON-schema response_format are ignored."
            )
        return kwargs

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        tokenizer = self.get_tokenizer()
        conversation, mm_data, mm_uuids = parse_chat_messages(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        prompt_raw = safe_apply_chat_template(
            tokenizer, messages, **self._template_kwargs(params)
        )

        prompt = parse_dec_only_prompt(prompt_raw)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        tokenizer = self.get_tokenizer()
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            messages,
            self.model_config,
            content_format="string",
            media_io_kwargs=params.media_io_kwargs,
            mm_processor_kwargs=params.mm_processor_kwargs,
        )

        prompt_raw = await self._apply_chat_template_async(
            tokenizer, messages, **self._template_kwargs(params)
        )

        prompt = parse_dec_only_prompt(prompt_raw)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return conversation, prompt
