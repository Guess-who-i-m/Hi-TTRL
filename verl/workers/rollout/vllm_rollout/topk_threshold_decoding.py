# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Top-k threshold decoding support for vLLM rollout.

Requests opt in by putting a ``topk_threshold_decoding`` dict in
``SamplingParams.extra_args``. Without that marker this processor is inert.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from vllm.sampling_params import SamplingParams as VLLMSamplingParams
from vllm.v1.sample.logits_processor import BatchUpdate, LogitsProcessor
from vllm.v1.sample.logits_processor.builtin import process_dict_updates


TOPK_THRESHOLD_DECODING_EXTRA_ARG = "topk_threshold_decoding"


@dataclass(frozen=True)
class TopKThresholdDecodingConfig:
    top_k: int
    mode: str
    delta: float
    rho: float
    beta: float


class TopKThresholdLogitsProcessor(LogitsProcessor):
    """Filter top-k tokens, then sample from a flattened retained distribution."""

    @classmethod
    def validate_params(cls, params: VLLMSamplingParams) -> None:
        extra_args = getattr(params, "extra_args", None)
        if not extra_args or TOPK_THRESHOLD_DECODING_EXTRA_ARG not in extra_args:
            return
        cls._parse_config(extra_args[TOPK_THRESHOLD_DECODING_EXTRA_ARG])

    @staticmethod
    def _parse_config(raw_config: Any) -> TopKThresholdDecodingConfig:
        if not isinstance(raw_config, dict):
            raise ValueError(
                f"{TOPK_THRESHOLD_DECODING_EXTRA_ARG} must be a dict, got "
                f"{type(raw_config)!r}."
            )

        top_k = raw_config.get("top_k")
        mode = raw_config.get("mode", "relative")
        delta = raw_config.get("delta", 0.01)
        rho = raw_config.get("rho", 0.1)
        beta = raw_config.get("beta", 0.3)
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError(
                f"{TOPK_THRESHOLD_DECODING_EXTRA_ARG}.top_k must be a positive int."
            )
        if mode not in {"absolute", "relative"}:
            raise ValueError(
                f"{TOPK_THRESHOLD_DECODING_EXTRA_ARG}.mode must be "
                "'absolute' or 'relative'."
            )
        if isinstance(delta, bool) or not isinstance(delta, (int, float)):
            raise ValueError(
                f"{TOPK_THRESHOLD_DECODING_EXTRA_ARG}.delta must be a float in [0, 1]."
            )
        delta = float(delta)
        if not math.isfinite(delta) or delta < 0.0 or delta > 1.0:
            raise ValueError(
                f"{TOPK_THRESHOLD_DECODING_EXTRA_ARG}.delta must be a float in [0, 1]."
            )
        if isinstance(rho, bool) or not isinstance(rho, (int, float)):
            raise ValueError(
                f"{TOPK_THRESHOLD_DECODING_EXTRA_ARG}.rho must be a float in (0, 1]."
            )
        rho = float(rho)
        if not math.isfinite(rho) or rho <= 0.0 or rho > 1.0:
            raise ValueError(
                f"{TOPK_THRESHOLD_DECODING_EXTRA_ARG}.rho must be a float in (0, 1]."
            )
        if isinstance(beta, bool) or not isinstance(beta, (int, float)):
            raise ValueError(
                f"{TOPK_THRESHOLD_DECODING_EXTRA_ARG}.beta must be a float in [0, 1]."
            )
        beta = float(beta)
        if not math.isfinite(beta) or beta < 0.0 or beta > 1.0:
            raise ValueError(
                f"{TOPK_THRESHOLD_DECODING_EXTRA_ARG}.beta must be a float in [0, 1]."
            )

        return TopKThresholdDecodingConfig(
            top_k=top_k,
            mode=mode,
            delta=delta,
            rho=rho,
            beta=beta,
        )

    def __init__(self, vllm_config: Any, device: Any, is_pin_memory: bool) -> None:
        _ = vllm_config, device, is_pin_memory
        self.req_info: dict[int, TopKThresholdDecodingConfig] = {}

    def is_argmax_invariant(self) -> bool:
        return False

    def update_state(self, batch_update: BatchUpdate | None) -> None:
        def new_state(
            params: VLLMSamplingParams,
            prompt_token_ids: list[int] | None,
            output_token_ids: list[int],
        ) -> TopKThresholdDecodingConfig | None:
            _ = prompt_token_ids, output_token_ids
            extra_args = getattr(params, "extra_args", None)
            if not extra_args or TOPK_THRESHOLD_DECODING_EXTRA_ARG not in extra_args:
                return None
            return self._parse_config(extra_args[TOPK_THRESHOLD_DECODING_EXTRA_ARG])

        process_dict_updates(self.req_info, batch_update, new_state)

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if not self.req_info:
            return logits

        vocab_size = logits.shape[-1]
        configs = sorted(set(self.req_info.values()), key=repr)
        for config in configs:
            row_indices = [
                row_idx
                for row_idx, row_config in self.req_info.items()
                if row_config == config
            ]
            rows = torch.tensor(row_indices, dtype=torch.long, device=logits.device)
            row_logits = logits.index_select(0, rows)
            top_k = min(config.top_k, vocab_size)
            top_logits, top_indices = torch.topk(row_logits, k=top_k, dim=-1)

            if config.mode == "relative":
                keep_mask = top_logits >= top_logits[:, :1] + math.log(config.rho)
            else:
                log_normalizers = torch.logsumexp(row_logits, dim=-1, keepdim=True)
                top_probs = torch.exp(top_logits - log_normalizers)
                keep_mask = top_probs > config.delta
                keep_mask[:, 0] |= ~torch.any(keep_mask, dim=-1)

            retained_logits = (
                torch.zeros_like(top_logits)
                if config.beta == 0.0
                else top_logits * config.beta
            )
            retained_logits = torch.where(
                keep_mask,
                retained_logits,
                torch.full_like(top_logits, float("-inf")),
            )
            filtered_logits = torch.full_like(row_logits, float("-inf"))
            filtered_logits.scatter_(dim=-1, index=top_indices, src=retained_logits)
            logits[rows] = filtered_logits

        return logits


TopKThresholdUniformLogitsProcessor = TopKThresholdLogitsProcessor
