# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""Two-phase adaptive Hint sampling for TTRL.

The flow per training step:

  Phase 1: sample ``phase1_n_samples`` rollouts per prompt via the existing
           rollout. Compute majority-vote consistency ratio per prompt.
  Classify: prompts split into normal / low / high based on the ratio.
  Phase 2: low prompts get one alpha-power Hint (block_size, low_num_blocks);
           high prompts get ``num_hints_high`` independent Hints (high_num_blocks
           each). After the Hint is built, sample additional rollouts with
           prompt+hint as input.

Final DataProto has variable rows per prompt: normal prompts keep only phase-1
rollouts, while triggered prompts keep phase-1 plus phase-2 rollouts. Phase-2
outputs are repackaged as ``original_prompt -> hint + continuation`` so the
Hint is visible during voting, reward computation, and actor training.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from verl import DataProto
from verl.utils.model import compute_position_id_with_mask
from verl.utils.reward_score.ttrl_math import extract_answer, simplify_expression_string
from verl.utils.torch_functional import get_response_mask, pad_2d_list_to_length


TOPK_THRESHOLD_DECODING_EXTRA_ARG = "topk_threshold_decoding"


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class AdaptiveHintConfig:
    """Knobs for the two-phase adaptive Hint sampling.

    Defaults match the design doc / todo.md.
    """

    phase1_n_samples: int = 16
    low_threshold: float = 0.25
    high_threshold: float = 0.75

    # Independent toggles for the two trigger branches. Useful for ablations:
    # set ``enable_low=True, enable_high=False`` to only test the low-consistency
    # branch (high-consistency prompts fall through to the normal path), and vice
    # versa.
    enable_low: bool = True
    enable_high: bool = True

    # Hint generation (alpha-power importance resampling). ``alpha`` is the
    # low-consensus sharpening exponent; ``high_alpha`` is the high-consensus
    # flattening exponent.
    alpha: float = 4.0
    high_alpha: float = 0.25
    hint_block_size: int = 128
    low_num_blocks: int = 4
    high_num_blocks: int = 2
    num_hints_high: int = 4
    hint_num_samples: int = 16

    # Phase 2 sampling counts
    phase2_n_low: int = 16
    phase2_n_per_hint_high: int = 4

    # High-consensus Phase-2 top-k threshold decoding. This keeps a subset of
    # top-k tokens by absolute/relative threshold, then samples with p^beta.
    # Temperature/top-p/top-k and penalties still come from the global rollout
    # SamplingParams.
    high_phase2_threshold_decoding: bool = True
    high_phase2_threshold_mode: str = "relative"
    high_phase2_threshold_top_k: int = 5
    high_phase2_threshold_delta: float = 0.01
    high_phase2_threshold_rho: float = 0.1
    high_phase2_threshold_beta: float = 0.3

    # Final number of votes per prompt (apply_ttrl_gt 's ``n``)
    # NOTE: n_total is now only used for triggered prompts; normal prompts use
    # phase1_n_samples. The actual per-prompt count is returned alongside the
    # DataProto by adaptive_hint_rollout.
    n_total: int = 32

    def __post_init__(self) -> None:
        self.low_threshold = self._coerce_float("low_threshold", self.low_threshold)
        self.high_threshold = self._coerce_float("high_threshold", self.high_threshold)
        self.alpha = self._coerce_float("alpha", self.alpha)
        self.high_alpha = self._coerce_float("high_alpha", self.high_alpha)
        self.high_phase2_threshold_delta = self._coerce_float(
            "high_phase2_threshold_delta", self.high_phase2_threshold_delta
        )
        self.high_phase2_threshold_rho = self._coerce_float(
            "high_phase2_threshold_rho", self.high_phase2_threshold_rho
        )
        self.high_phase2_threshold_beta = self._coerce_float(
            "high_phase2_threshold_beta", self.high_phase2_threshold_beta
        )

        if self.high_phase2_threshold_mode not in {"absolute", "relative"}:
            raise ValueError(
                "high_phase2_threshold_mode must be 'absolute' or 'relative'."
            )
        if (
            isinstance(self.high_phase2_threshold_top_k, bool)
            or not isinstance(self.high_phase2_threshold_top_k, int)
            or self.high_phase2_threshold_top_k <= 0
        ):
            raise ValueError("high_phase2_threshold_top_k must be a positive int.")
        if (
            not math.isfinite(self.high_phase2_threshold_delta)
            or self.high_phase2_threshold_delta < 0.0
            or self.high_phase2_threshold_delta > 1.0
        ):
            raise ValueError("high_phase2_threshold_delta must be in [0, 1].")
        if (
            not math.isfinite(self.high_phase2_threshold_rho)
            or self.high_phase2_threshold_rho <= 0.0
            or self.high_phase2_threshold_rho > 1.0
        ):
            raise ValueError("high_phase2_threshold_rho must be in (0, 1].")
        if (
            not math.isfinite(self.high_phase2_threshold_beta)
            or self.high_phase2_threshold_beta < 0.0
            or self.high_phase2_threshold_beta > 1.0
        ):
            raise ValueError("high_phase2_threshold_beta must be in [0, 1].")

    @staticmethod
    def _coerce_float(name: str, value: Any) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be a finite float, got {value!r}.")
        try:
            out = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite float, got {value!r}.") from exc
        if not math.isfinite(out):
            raise ValueError(f"{name} must be a finite float, got {value!r}.")
        return out


# --------------------------------------------------------------------------- #
# Voting / classification helpers
# --------------------------------------------------------------------------- #
def compute_consistency_ratio(answers: List[str]) -> Tuple[float, str]:
    """Return ``(majority_count / len(answers), majority_answer)``.

    Uses the same normalization as ``ttrl_utils._majority_vote`` so the
    classification matches the eventual pseudo-label voting.
    """
    if not answers:
        return 0.0, ""
    extracted = [extract_answer(a) for a in answers]
    extracted = [simplify_expression_string(a) for a in extracted if a is not None]
    if not extracted:
        return 0.0, ""
    counter = Counter(extracted)
    majority_answer, majority_count = counter.most_common(1)[0]
    return majority_count / len(answers), majority_answer


def summarize_answer_set(answers: List[str]) -> Tuple[float, str, float, int]:
    """Return consistency, majority answer, parse rate, and unique answer count."""
    if not answers:
        return 0.0, "", 0.0, 0
    extracted = [extract_answer(a) for a in answers]
    valid = [simplify_expression_string(a) for a in extracted if a is not None]
    if not valid:
        return 0.0, "", 0.0, 0
    counter = Counter(valid)
    majority_answer, majority_count = counter.most_common(1)[0]
    return majority_count / len(answers), majority_answer, len(valid) / len(answers), len(counter)


def _safe_mean(values: List[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def _safe_max(values: List[float]) -> float:
    return float(np.max(values)) if values else 0.0


def _safe_min(values: List[float]) -> float:
    return float(np.min(values)) if values else 0.0


def _safe_rate(count: int, total: int) -> float:
    return float(count / total) if total else 0.0


def _build_high_phase2_threshold_kwargs(cfg: AdaptiveHintConfig) -> Dict[str, Any]:
    """Return top-k threshold extras while preserving global vLLM sampling."""
    if not cfg.high_phase2_threshold_decoding:
        return {}

    return {
        "extra_args": {
            TOPK_THRESHOLD_DECODING_EXTRA_ARG: {
                "top_k": cfg.high_phase2_threshold_top_k,
                "mode": cfg.high_phase2_threshold_mode,
                "delta": cfg.high_phase2_threshold_delta,
                "rho": cfg.high_phase2_threshold_rho,
                "beta": cfg.high_phase2_threshold_beta,
            }
        },
    }


def classify_prompts(
    phase1_decoded: List[List[str]],
    cfg: AdaptiveHintConfig,
) -> Tuple[List[int], List[int], List[int]]:
    """Split prompt indices into ``(normal, low, high)`` by consistency ratio.

    When ``cfg.enable_low`` (resp. ``cfg.enable_high``) is False, prompts that
    would have been routed to the corresponding branch are merged into the
    ``normal`` group (i.e. they re-use phase-1 samples without Hint).
    """
    normal, low, high = [], [], []
    for i, comps in enumerate(phase1_decoded):
        r, _ = compute_consistency_ratio(comps)
        if cfg.enable_low and r < cfg.low_threshold:
            low.append(i)
        elif cfg.enable_high and r > cfg.high_threshold:
            high.append(i)
        else:
            normal.append(i)
    return normal, low, high


# --------------------------------------------------------------------------- #
# Importance resampling (matches run_power_hint_experiment.candidates_from_outputs)
# --------------------------------------------------------------------------- #
def importance_resample(
    logprob_sums: List[float],
    power_logprob_sums: List[float],
    alpha: float,
    rng: random.Random,
) -> int:
    """Sample one candidate index with weight ``alpha * log p_base - log q``.

    Identical to ``normalize_log_weights`` + ``sample_candidate_index`` from
    hint_with_mh_llm/run_power_hint_experiment.py.
    """
    log_w = [alpha * pp - q for q, pp in zip(logprob_sums, power_logprob_sums)]
    finite = [v for v in log_w if math.isfinite(v)]
    if not finite:
        return rng.randrange(len(log_w))
    m = max(finite)
    weights = [math.exp(v - m) if math.isfinite(v) else 0.0 for v in log_w]
    s = sum(weights)
    if s <= 0:
        return rng.randrange(len(log_w))
    weights = [w / s for w in weights]
    return rng.choices(range(len(weights)), weights=weights, k=1)[0]


# --------------------------------------------------------------------------- #
# DataProto helpers
# --------------------------------------------------------------------------- #
def _strip_left_pad(token_ids: torch.Tensor, pad_token_id: int) -> List[int]:
    """Return raw prompt token ids with left-padding stripped."""
    nz = torch.nonzero(token_ids != pad_token_id, as_tuple=False)
    if nz.numel() == 0:
        return []
    start = nz[0][0].item()
    return token_ids[start:].tolist()


def _make_left_padded_gen_batch(
    token_ids_list: List[List[int]],
    pad_token_id: int,
    eos_token_id,
    device: torch.device,
    extra_meta: Dict | None = None,
) -> DataProto:
    """Build a DataProto suitable for ``actor_rollout_wg.generate_sequences``.

    Each entry is a flat list of token ids (prompt or prompt+hint). They are
    left-padded to the longest entry in the batch. Position ids are computed
    from the attention mask so that pad positions get position 0.
    """
    from tensordict import TensorDict

    max_len = max(len(t) for t in token_ids_list)
    bsz = len(token_ids_list)

    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, ids in enumerate(token_ids_list):
        L = len(ids)
        input_ids[i, max_len - L :] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, max_len - L :] = 1
    position_ids = compute_position_id_with_mask(attention_mask)

    raw_prompt_ids = np.array(
        [_strip_left_pad(input_ids[i], pad_token_id) for i in range(bsz)],
        dtype=object,
    )

    batch = TensorDict(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        },
        batch_size=bsz,
    ).to(device)

    proto = DataProto(
        batch=batch,
        non_tensor_batch={"raw_prompt_ids": raw_prompt_ids},
        meta_info={"eos_token_id": eos_token_id, "pad_token_id": pad_token_id,
                   "_verl_auto_padding": True},
    )
    if extra_meta:
        proto.meta_info.update(extra_meta)
    return proto


def _decode_phase_responses(
    phase_output: DataProto,
    n_per_prompt: int,
    tokenizer,
) -> List[List[str]]:
    """Decode responses from a phase output, grouped by prompt.

    ``phase_output`` is shape ``(num_prompts * n_per_prompt, ...)``.
    """
    total = len(phase_output)
    assert total % n_per_prompt == 0
    num_prompts = total // n_per_prompt

    grouped: List[List[str]] = []
    for i in range(num_prompts):
        comps: List[str] = []
        for j in range(n_per_prompt):
            row = phase_output[i * n_per_prompt + j]
            prompt_len = row.batch["prompts"].shape[-1]
            response_ids = row.batch["responses"]
            valid_len = int(row.batch["attention_mask"][prompt_len:].sum().item())
            valid_ids = response_ids[:valid_len]
            comps.append(tokenizer.decode(valid_ids, skip_special_tokens=True))
        grouped.append(comps)
    return grouped


def _decode_variable_responses(
    phase_output: DataProto,
    per_prompt_n: List[int],
    tokenizer,
) -> List[List[str]]:
    """Decode responses from a variable-size per-prompt rollout output."""
    assert len(phase_output) == sum(per_prompt_n)

    grouped: List[List[str]] = []
    offset = 0
    for n in per_prompt_n:
        comps: List[str] = []
        for j in range(n):
            row = phase_output[offset + j]
            prompt_len = row.batch["prompts"].shape[-1]
            response_ids = row.batch["responses"]
            valid_len = int(row.batch["attention_mask"][prompt_len:].sum().item())
            valid_ids = response_ids[:valid_len]
            comps.append(tokenizer.decode(valid_ids, skip_special_tokens=True))
        grouped.append(comps)
        offset += n
    return grouped


def _simplified_answers_from_decoded(grouped_decoded: List[List[str]]) -> List[str]:
    row_answers: List[str] = []
    for comps in grouped_decoded:
        for response in comps:
            answer = extract_answer(response)
            row_answers.append("" if answer is None else simplify_expression_string(answer))
    return row_answers


def _extract_valid_response_ids(row: DataProto) -> List[int]:
    """Pull right-pad-stripped response token ids for a single row."""
    prompt_len = row.batch["prompts"].shape[-1]
    response_ids = row.batch["responses"]
    valid_len = int(row.batch["attention_mask"][prompt_len:].sum().item())
    return response_ids[:valid_len].tolist()


# --------------------------------------------------------------------------- #
# Hint generation -- block-wise alpha-power resampling
# --------------------------------------------------------------------------- #
def build_hints_batch(
    actor_rollout_wg,
    base_prompt_ids: List[List[int]],
    targets: List[Tuple[int, int, int, float]],
    cfg: AdaptiveHintConfig,
    pad_token_id: int,
    eos_token_id,
    device: torch.device,
    seed: int,
    eos_token_ids_set: set | None = None,
) -> Dict[Tuple[int, int], List[int]]:
    """Build Hints in lockstep (block-wise) for a heterogeneous set of targets.

    targets[k] = (prompt_idx i, hint_idx j, num_blocks, alpha for this hint).
    Returns a dict keyed by ``(i, j)`` with the assembled hint token-id list.
    """
    if not targets:
        return {}

    # Per-target state.
    hints: Dict[Tuple[int, int], List[int]] = {(i, j): [] for i, j, _, _ in targets}
    rngs: Dict[Tuple[int, int], random.Random] = {
        (i, j): random.Random(seed + i * 1000 + j) for i, j, _, _ in targets
    }
    target_blocks = {(i, j): nb for i, j, nb, _ in targets}
    target_alphas = {(i, j): alpha for i, j, _, alpha in targets}
    done: Dict[Tuple[int, int], bool] = {(i, j): False for i, j, _, _ in targets}

    eos_token_ids_set = eos_token_ids_set or set()

    max_blocks = max(nb for _, _, nb, _ in targets)
    for block_idx in range(max_blocks):
        active = [
            (i, j) for i, j, _, _ in targets
            if not done[(i, j)] and target_blocks[(i, j)] > block_idx
        ]
        if not active:
            break

        # Compose prompt + current hint for each active target.
        flat_inputs = [list(base_prompt_ids[i]) + list(hints[(i, j)]) for i, j in active]
        gen_batch = _make_left_padded_gen_batch(
            token_ids_list=flat_inputs,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            device=device,
            extra_meta={
                "kwargs": {
                    "n": cfg.hint_num_samples,
                    "max_tokens": cfg.hint_block_size,
                    "logprobs": 1,
                    "return_power_logprobs": True,
                }
            },
        )
        out = actor_rollout_wg.generate_sequences(gen_batch)

        # Drop any auto-padding rows added to satisfy DP-chunk divisibility.
        # ``out`` should have exactly len(active) * hint_num_samples real rows.
        n_real = len(active) * cfg.hint_num_samples
        if len(out) > n_real:
            out = out[:n_real]

        # ``out`` is shape (len(active) * hint_num_samples, ...). Per active target,
        # importance-resample one of its candidates and append to its hint.
        n_cands = cfg.hint_num_samples
        q_arr = out.non_tensor_batch["rollout_log_probs_var"]
        p_arr = out.non_tensor_batch["rollout_power_log_probs"]
        for k, (i, j) in enumerate(active):
            base = k * n_cands
            q_sums = [float(np.sum(q_arr[base + s])) for s in range(n_cands)]
            p_sums = [float(np.sum(p_arr[base + s])) for s in range(n_cands)]
            sel = importance_resample(q_sums, p_sums, target_alphas[(i, j)], rngs[(i, j)])

            chosen_ids = _extract_valid_response_ids(out[base + sel])
            hint_piece = list(chosen_ids)
            if hint_piece and hint_piece[-1] in eos_token_ids_set:
                # EOS is a stop marker, not useful hint content. Keeping it
                # would mask out the phase-2 continuation after repackaging.
                hint_piece = hint_piece[:-1]
            hints[(i, j)].extend(hint_piece)

            if len(chosen_ids) < cfg.hint_block_size:
                # Generation stopped early (EOS / max_model_len): mark done.
                done[(i, j)] = True
            elif chosen_ids and chosen_ids[-1] in eos_token_ids_set:
                done[(i, j)] = True
    return hints


# --------------------------------------------------------------------------- #
# Phase-2 output repackaging
# --------------------------------------------------------------------------- #
def _repackage_phase2_to_phase1(
    phase2_output: DataProto,
    phase2_owner_prompt_idx: List[int],
    hint_ids_per_row: List[List[int]],
    phase1_output: DataProto,
    phase1_n: int,
    response_length: int,
    eos_token_id,
    pad_token_id: int,
) -> DataProto:
    """Return a DataProto where each phase-2 row trains on
    ``prompt -> hint + continuation``.

    ``prompts`` comes from the original (no-hint) prompt. ``responses`` is the
    concatenation of the hint tokens and the phase-2 generated continuation,
    padded/truncated to ``response_length``. This makes the full hint visible
    during majority voting, reward computation, and training.
    """
    from tensordict import TensorDict

    k = len(phase2_output)
    assert len(phase2_owner_prompt_idx) == k
    assert len(hint_ids_per_row) == k

    device = phase1_output.batch["prompts"].device

    # Pull representative prompt rows from phase1.
    rep_indices = [pi * phase1_n for pi in phase2_owner_prompt_idx]
    rep = phase1_output.select_idxs(np.array(rep_indices, dtype=np.int64))
    prompts_tensor = rep.batch["prompts"]                # (k, prompt_length)
    prompt_attn = rep.batch["attention_mask"][:, :prompts_tensor.shape[-1]]
    prompt_pos = rep.batch["position_ids"][..., :prompts_tensor.shape[-1]]

    # Build responses as hint_ids + continuation_ids, padded to response_length.
    responses_list = []
    for row_idx in range(k):
        hint_ids = list(hint_ids_per_row[row_idx])
        cont_ids = list(_extract_valid_response_ids(phase2_output[row_idx]))
        combined = hint_ids + cont_ids
        if len(combined) >= response_length:
            combined = combined[:response_length]
        else:
            combined = combined + [pad_token_id] * (response_length - len(combined))
        responses_list.append(combined)

    responses = torch.tensor(responses_list, dtype=torch.long, device=device)

    # Response attention mask: ones until first EOS (or end of sequence).
    # Stored hint tokens have EOS stripped, so the mask flows through them to
    # the phase-2 continuation.
    response_attn = get_response_mask(
        response_id=responses, eos_token=eos_token_id, dtype=prompt_attn.dtype
    )

    input_ids = torch.cat([prompts_tensor, responses], dim=-1)
    attention_mask = torch.cat([prompt_attn, response_attn], dim=-1)

    delta = torch.arange(1, response_length + 1, device=prompt_pos.device)
    delta = delta.unsqueeze(0).expand(k, -1)
    if prompt_pos.dim() == 3:  # qwen2vl mrope
        delta = delta.view(k, 1, -1).expand(k, prompt_pos.shape[1], -1)
    response_pos = prompt_pos[..., -1:] + delta
    position_ids = torch.cat([prompt_pos, response_pos], dim=-1)

    new_batch = TensorDict(
        {
            "prompts": prompts_tensor,
            "responses": responses,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        },
        batch_size=k,
    )
    if "rollout_log_probs" in phase1_output.batch.keys():
        # Phase-2 responses are not on-policy (hint prefix was importance-resampled),
        # so we fill rollout_log_probs with -1 to signal "unknown".
        new_batch["rollout_log_probs"] = torch.full(
            (k, response_length), -1.0, dtype=torch.float32, device=device
        )

    return DataProto(batch=new_batch, non_tensor_batch={}, meta_info=phase1_output.meta_info)


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #
def adaptive_hint_rollout(
    gen_batch: DataProto,
    phase1_output: DataProto,
    actor_rollout_wg,
    tokenizer,
    cfg: AdaptiveHintConfig,
    response_length: int,
    seed: int = 0,
) -> Tuple[DataProto, List[int]]:
    """Drive the full two-phase adaptive Hint pipeline.

    Returns
    -------
    gen_batch_output : DataProto
        Concatenated rollout output. Normal prompts contribute
        ``phase1_n_samples`` rows; triggered prompts contribute
        ``phase1_n_samples + phase2_n`` rows. The per-prompt block ordering is
        ``[ phase1, (phase2 if triggered) ]``.
    per_prompt_n : List[int]
        Number of samples per prompt (length ``batch_size``). Normal prompts
        have ``phase1_n_samples``; triggered have ``phase1_n_samples + phase2``.
        This list is consumed by ``apply_ttrl_gt_variable`` and by the
        variable-repeat logic in ``ray_trainer``.
    """
    assert cfg.n_total >= cfg.phase1_n_samples, (
        f"n_total ({cfg.n_total}) must be >= phase1_n_samples ({cfg.phase1_n_samples})"
    )
    bsz = len(gen_batch)
    pad_token_id = tokenizer.pad_token_id
    eos_token_id = phase1_output.meta_info.get("eos_token_id") or tokenizer.eos_token_id
    device = phase1_output.batch["prompts"].device

    # --- Phase 1 decode + classification ---------------------------------- #
    phase1_decoded = _decode_phase_responses(phase1_output, cfg.phase1_n_samples, tokenizer)
    normal, low, high = classify_prompts(phase1_decoded, cfg)
    route_by_prompt = ["normal"] * bsz
    for i in low:
        route_by_prompt[i] = "low"
    for i in high:
        route_by_prompt[i] = "high"

    phase1_consistency: List[float] = []
    phase1_majority_answer: List[str] = []
    phase1_valid_answer_rate: List[float] = []
    phase1_unique_answer_count: List[int] = []
    for comps in phase1_decoded:
        ratio, majority_answer, valid_rate, unique_count = summarize_answer_set(comps)
        phase1_consistency.append(ratio)
        phase1_majority_answer.append(majority_answer)
        phase1_valid_answer_rate.append(valid_rate)
        phase1_unique_answer_count.append(unique_count)

    # --- Extract base prompt token ids (raw, no padding) ------------------ #
    base_prompt_ids: List[List[int]] = []
    for i in range(bsz):
        # Use the first phase-1 row of each prompt: prompts tensor is left-padded
        # to prompt_length, so strip pad.
        row = phase1_output[i * cfg.phase1_n_samples]
        base_prompt_ids.append(_strip_left_pad(row.batch["prompts"], pad_token_id))

    # --- Build Hints (low + high in one block-wise loop) ------------------ #
    eos_set = {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id or [])
    hint_targets: List[Tuple[int, int, int, float]] = []
    for i in low:
        hint_targets.append((i, 0, cfg.low_num_blocks, cfg.alpha))
    for i in high:
        for j in range(cfg.num_hints_high):
            hint_targets.append((i, j, cfg.high_num_blocks, cfg.high_alpha))
    hints = build_hints_batch(
        actor_rollout_wg=actor_rollout_wg,
        base_prompt_ids=base_prompt_ids,
        targets=hint_targets,
        cfg=cfg,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
        device=device,
        seed=seed,
        eos_token_ids_set=eos_set,
    )

    # --- Phase 2 sampling: low (n=phase2_n_low) and high (n=phase2_n_per_hint_high)
    # are launched as two separate calls because vLLM's ``n`` is per-request and
    # the two groups need different counts. Within each call all rows are batched
    # together.
    repackaged_chunks: Dict[int, List[DataProto]] = {i: [] for i in low + high}

    if low:
        low_inputs = [
            list(base_prompt_ids[i]) + list(hints[(i, 0)]) for i in low
        ]
        low_owner = [i for i in low]
        # Cap max_tokens so prompt+hint+response <= prompt_length + response_length
        # bound. Worst-case hint = low_num_blocks * hint_block_size.
        max_tokens_low = max(
            16, response_length - cfg.low_num_blocks * cfg.hint_block_size
        )
        low_batch = _make_left_padded_gen_batch(
            token_ids_list=low_inputs,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            device=device,
            extra_meta={"kwargs": {"n": cfg.phase2_n_low, "max_tokens": max_tokens_low}},
        )
        low_out = actor_rollout_wg.generate_sequences(low_batch)
        # vLLM expands n internally: shape becomes (len(low) * n, ...)
        # Drop any auto-padding rows added for DP-chunk divisibility.
        n_real_low = len(low_owner) * cfg.phase2_n_low
        if len(low_out) > n_real_low:
            low_out = low_out[:n_real_low]
        low_owner_full = [oi for oi in low_owner for _ in range(cfg.phase2_n_low)]
        # Each row in low_out used hint (i, 0); replicate once per phase2 sample.
        low_hints_per_row = [list(hints[(oi, 0)]) for oi in low_owner
                             for _ in range(cfg.phase2_n_low)]
        low_repacked = _repackage_phase2_to_phase1(
            phase2_output=low_out,
            phase2_owner_prompt_idx=low_owner_full,
            hint_ids_per_row=low_hints_per_row,
            phase1_output=phase1_output,
            phase1_n=cfg.phase1_n_samples,
            response_length=response_length,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )
        # Group rows back per source prompt.
        for k, oi in enumerate(low_owner_full):
            repackaged_chunks[oi].append(low_repacked[k:k + 1])

    if high:
        high_inputs: List[List[int]] = []
        high_owner: List[int] = []
        for i in high:
            for j in range(cfg.num_hints_high):
                high_inputs.append(list(base_prompt_ids[i]) + list(hints[(i, j)]))
                high_owner.append(i)
        high_kwargs = {
            "n": cfg.phase2_n_per_hint_high,
            "max_tokens": max(
                16, response_length - cfg.high_num_blocks * cfg.hint_block_size
            ),
        }
        high_kwargs.update(_build_high_phase2_threshold_kwargs(cfg))
        high_batch = _make_left_padded_gen_batch(
            token_ids_list=high_inputs,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            device=device,
            extra_meta={"kwargs": high_kwargs},
        )
        high_out = actor_rollout_wg.generate_sequences(high_batch)
        # Drop any auto-padding rows added for DP-chunk divisibility.
        n_real_high = len(high_owner) * cfg.phase2_n_per_hint_high
        if len(high_out) > n_real_high:
            high_out = high_out[:n_real_high]
        high_owner_full = [oi for oi in high_owner for _ in range(cfg.phase2_n_per_hint_high)]
        # high_owner parallel to high_inputs; build hint list tracking which
        # hint index j was used for each (prompt, hint) pair, then replicate.
        high_hint_ids_base: List[List[int]] = []
        _j_counter: Dict[int, int] = {}
        for oi in high_owner:
            j = _j_counter.get(oi, 0)
            high_hint_ids_base.append(list(hints[(oi, j)]))
            _j_counter[oi] = j + 1
        high_hints_per_row = [h for h in high_hint_ids_base
                              for _ in range(cfg.phase2_n_per_hint_high)]
        high_repacked = _repackage_phase2_to_phase1(
            phase2_output=high_out,
            phase2_owner_prompt_idx=high_owner_full,
            hint_ids_per_row=high_hints_per_row,
            phase1_output=phase1_output,
            phase1_n=cfg.phase1_n_samples,
            response_length=response_length,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
        )
        for k, oi in enumerate(high_owner_full):
            repackaged_chunks[oi].append(high_repacked[k:k + 1])

    # --- Assemble final output: variable rows per prompt ---
    # Normal prompts: phase1 only (phase1_n_samples rows).
    # Triggered prompts: phase1 + phase2 (n_total rows).
    phase2_per_prompt = cfg.n_total - cfg.phase1_n_samples
    chunks_to_concat: List[DataProto] = []
    per_prompt_n: List[int] = []
    for i in range(bsz):
        # Phase1 slice of this prompt.
        p1_slice = phase1_output[i * cfg.phase1_n_samples:(i + 1) * cfg.phase1_n_samples]
        chunks_to_concat.append(p1_slice)

        if i in normal:
            per_prompt_n.append(cfg.phase1_n_samples)
        else:
            phase2_rows = repackaged_chunks[i]
            assert len(phase2_rows) == phase2_per_prompt, (
                f"prompt {i}: expected {phase2_per_prompt} phase-2 rows, got {len(phase2_rows)}"
            )
            chunks_to_concat.extend(phase2_rows)
            per_prompt_n.append(cfg.n_total)

    # The phase-1 slices carry non_tensor_batch keys (raw_prompt_ids etc.) that
    # phase-2 repackaged outputs don't have. Strip phase-1 slices to a minimal
    # set of fields so concat works without key-mismatch issues.
    minimal_chunks: List[DataProto] = []
    keep_batch_keys = {"prompts", "responses", "input_ids", "attention_mask",
                       "position_ids", "rollout_log_probs"}
    for c in chunks_to_concat:
        new_batch = c.batch.select(*[k for k in c.batch.keys() if k in keep_batch_keys])
        minimal_chunks.append(
            DataProto(batch=new_batch, non_tensor_batch={}, meta_info=c.meta_info)
        )

    final = DataProto.concat(minimal_chunks)
    assert len(final) == sum(per_prompt_n)

    # Attach row-level diagnostics. These arrays survive the later union with
    # the repeated prompt batch and make reward/advantage metrics route-aware.
    row_route: List[str] = []
    row_phase: List[str] = []
    row_phase1_consistency: List[float] = []
    row_phase1_majority_answer: List[str] = []
    row_phase1_valid_answer_rate: List[float] = []
    row_phase1_unique_answer_count: List[int] = []
    row_sample_idx: List[int] = []
    for i in range(bsz):
        for j in range(cfg.phase1_n_samples):
            row_route.append(route_by_prompt[i])
            row_phase.append("phase1")
            row_phase1_consistency.append(phase1_consistency[i])
            row_phase1_majority_answer.append(phase1_majority_answer[i])
            row_phase1_valid_answer_rate.append(phase1_valid_answer_rate[i])
            row_phase1_unique_answer_count.append(phase1_unique_answer_count[i])
            row_sample_idx.append(j)

        if route_by_prompt[i] != "normal":
            phase2_phase = f"phase2_{route_by_prompt[i]}"
            for j in range(phase2_per_prompt):
                row_route.append(route_by_prompt[i])
                row_phase.append(phase2_phase)
                row_phase1_consistency.append(phase1_consistency[i])
                row_phase1_majority_answer.append(phase1_majority_answer[i])
                row_phase1_valid_answer_rate.append(phase1_valid_answer_rate[i])
                row_phase1_unique_answer_count.append(phase1_unique_answer_count[i])
                row_sample_idx.append(cfg.phase1_n_samples + j)

    final_decoded = _decode_variable_responses(final, per_prompt_n, tokenizer)
    final_consistency: List[float] = []
    final_majority_answer: List[str] = []
    final_valid_answer_rate: List[float] = []
    final_unique_answer_count: List[int] = []
    for comps in final_decoded:
        ratio, majority_answer, valid_rate, unique_count = summarize_answer_set(comps)
        final_consistency.append(ratio)
        final_majority_answer.append(majority_answer)
        final_valid_answer_rate.append(valid_rate)
        final_unique_answer_count.append(unique_count)

    row_final_consistency: List[float] = []
    row_final_majority_answer: List[str] = []
    row_final_valid_answer_rate: List[float] = []
    row_final_unique_answer_count: List[int] = []
    for i, n in enumerate(per_prompt_n):
        row_final_consistency.extend([final_consistency[i]] * n)
        row_final_majority_answer.extend([final_majority_answer[i]] * n)
        row_final_valid_answer_rate.extend([final_valid_answer_rate[i]] * n)
        row_final_unique_answer_count.extend([final_unique_answer_count[i]] * n)

    final.non_tensor_batch["ttrl_route"] = np.array(row_route, dtype=object)
    final.non_tensor_batch["ttrl_phase"] = np.array(row_phase, dtype=object)
    final.non_tensor_batch["ttrl_sample_idx"] = np.array(row_sample_idx, dtype=np.int64)
    final.non_tensor_batch["ttrl_answer"] = np.array(
        _simplified_answers_from_decoded(final_decoded), dtype=object
    )
    final.non_tensor_batch["ttrl_phase1_consistency"] = np.array(row_phase1_consistency, dtype=np.float32)
    final.non_tensor_batch["ttrl_phase1_majority_gt"] = np.array(row_phase1_majority_answer, dtype=object)
    final.non_tensor_batch["ttrl_phase1_valid_answer_rate"] = np.array(row_phase1_valid_answer_rate, dtype=np.float32)
    final.non_tensor_batch["ttrl_phase1_unique_answer_count"] = np.array(row_phase1_unique_answer_count, dtype=np.int64)
    final.non_tensor_batch["ttrl_final_consistency"] = np.array(row_final_consistency, dtype=np.float32)
    final.non_tensor_batch["ttrl_final_majority_gt"] = np.array(row_final_majority_answer, dtype=object)
    final.non_tensor_batch["ttrl_final_valid_answer_rate"] = np.array(row_final_valid_answer_rate, dtype=np.float32)
    final.non_tensor_batch["ttrl_final_unique_answer_count"] = np.array(row_final_unique_answer_count, dtype=np.int64)

    def _idx_values(values: List[float], idxs: List[int]) -> List[float]:
        return [values[i] for i in idxs]

    def _change_rate(idxs: List[int]) -> float:
        if not idxs:
            return 0.0
        changed = sum(phase1_majority_answer[i] != final_majority_answer[i] for i in idxs)
        return _safe_rate(changed, len(idxs))

    def _target_distance(consistency: float) -> float:
        if consistency < cfg.low_threshold:
            return cfg.low_threshold - consistency
        if consistency > cfg.high_threshold:
            return consistency - cfg.high_threshold
        return 0.0

    def _in_target_rate(values: List[float], idxs: List[int]) -> float:
        if not idxs:
            return 0.0
        hits = sum(cfg.low_threshold <= values[i] <= cfg.high_threshold for i in idxs)
        return _safe_rate(hits, len(idxs))

    def _target_distance_mean(values: List[float], idxs: List[int]) -> float:
        return _safe_mean([_target_distance(values[i]) for i in idxs])

    def _target_distance_delta_mean(idxs: List[int]) -> float:
        return _safe_mean(
            [
                _target_distance(final_consistency[i]) - _target_distance(phase1_consistency[i])
                for i in idxs
            ]
        )

    def _target_distance_improved_rate(idxs: List[int]) -> float:
        if not idxs:
            return 0.0
        improved = sum(
            _target_distance(final_consistency[i]) < _target_distance(phase1_consistency[i])
            for i in idxs
        )
        return _safe_rate(improved, len(idxs))

    def _consistency_increased_rate(idxs: List[int]) -> float:
        if not idxs:
            return 0.0
        increased = sum(final_consistency[i] > phase1_consistency[i] for i in idxs)
        return _safe_rate(increased, len(idxs))

    def _consistency_decreased_rate(idxs: List[int]) -> float:
        if not idxs:
            return 0.0
        decreased = sum(final_consistency[i] < phase1_consistency[i] for i in idxs)
        return _safe_rate(decreased, len(idxs))

    route_indices = {
        "normal": normal,
        "low": low,
        "high": high,
        "triggered": low + high,
    }
    hint_low_lengths = [len(hints[(i, 0)]) for i in low]
    hint_high_lengths = [
        len(hints[(i, j)]) for i in high for j in range(cfg.num_hints_high)
    ]
    phase2_rows = len(final) - bsz * cfg.phase1_n_samples

    adaptive_metrics = {
        "adaptive_hint/route/normal_count": float(len(normal)),
        "adaptive_hint/route/low_count": float(len(low)),
        "adaptive_hint/route/high_count": float(len(high)),
        "adaptive_hint/route/triggered_count": float(len(low) + len(high)),
        "adaptive_hint/route/low_frac": _safe_rate(len(low), bsz),
        "adaptive_hint/route/high_frac": _safe_rate(len(high), bsz),
        "adaptive_hint/route/triggered_frac": _safe_rate(len(low) + len(high), bsz),
        "adaptive_hint/samples/phase1_rows": float(bsz * cfg.phase1_n_samples),
        "adaptive_hint/samples/phase2_rows": float(phase2_rows),
        "adaptive_hint/samples/final_rows": float(len(final)),
        "adaptive_hint/high_phase2_threshold/enabled": float(
            cfg.high_phase2_threshold_decoding
        ),
        "adaptive_hint/high_phase2_threshold/top_k": float(
            cfg.high_phase2_threshold_top_k
        ),
        "adaptive_hint/high_phase2_threshold/relative_mode": float(
            cfg.high_phase2_threshold_mode == "relative"
        ),
        "adaptive_hint/high_phase2_threshold/delta": float(
            cfg.high_phase2_threshold_delta
        ),
        "adaptive_hint/high_phase2_threshold/rho": float(
            cfg.high_phase2_threshold_rho
        ),
        "adaptive_hint/high_phase2_threshold/beta": float(
            cfg.high_phase2_threshold_beta
        ),
        "adaptive_hint/hint/low_alpha": float(cfg.alpha),
        "adaptive_hint/hint/high_alpha": float(cfg.high_alpha),
        "adaptive_hint/phase1/consistency_mean": _safe_mean(phase1_consistency),
        "adaptive_hint/phase1/consistency_min": _safe_min(phase1_consistency),
        "adaptive_hint/phase1/consistency_max": _safe_max(phase1_consistency),
        "adaptive_hint/phase1/in_target_rate": _in_target_rate(
            phase1_consistency, list(range(bsz))
        ),
        "adaptive_hint/phase1/target_distance_mean": _target_distance_mean(
            phase1_consistency, list(range(bsz))
        ),
        "adaptive_hint/phase1/valid_answer_rate_mean": _safe_mean(phase1_valid_answer_rate),
        "adaptive_hint/phase1/unique_answer_count_mean": _safe_mean(
            [float(v) for v in phase1_unique_answer_count]
        ),
        "adaptive_hint/final/consistency_mean": _safe_mean(final_consistency),
        "adaptive_hint/final/consistency_delta_mean": _safe_mean(
            [f - p for f, p in zip(final_consistency, phase1_consistency)]
        ),
        "adaptive_hint/final/majority_changed_rate": _change_rate(list(range(bsz))),
        "adaptive_hint/final/in_target_rate": _in_target_rate(
            final_consistency, list(range(bsz))
        ),
        "adaptive_hint/final/target_distance_mean": _target_distance_mean(
            final_consistency, list(range(bsz))
        ),
        "adaptive_hint/final/target_distance_delta_mean": _target_distance_delta_mean(
            list(range(bsz))
        ),
        "adaptive_hint/final/target_distance_improved_rate": _target_distance_improved_rate(
            list(range(bsz))
        ),
        "adaptive_hint/hint/low_length_mean": _safe_mean([float(v) for v in hint_low_lengths]),
        "adaptive_hint/hint/low_length_max": _safe_max([float(v) for v in hint_low_lengths]),
        "adaptive_hint/hint/high_length_mean": _safe_mean([float(v) for v in hint_high_lengths]),
        "adaptive_hint/hint/high_length_max": _safe_max([float(v) for v in hint_high_lengths]),
    }
    for route_name, idxs in route_indices.items():
        adaptive_metrics[f"adaptive_hint/{route_name}/phase1_consistency_mean"] = _safe_mean(
            _idx_values(phase1_consistency, idxs)
        )
        adaptive_metrics[f"adaptive_hint/{route_name}/final_consistency_mean"] = _safe_mean(
            _idx_values(final_consistency, idxs)
        )
        adaptive_metrics[f"adaptive_hint/{route_name}/consistency_delta_mean"] = _safe_mean(
            [final_consistency[i] - phase1_consistency[i] for i in idxs]
        )
        adaptive_metrics[f"adaptive_hint/{route_name}/majority_changed_rate"] = _change_rate(idxs)
        adaptive_metrics[f"adaptive_hint/{route_name}/phase1_in_target_rate"] = _in_target_rate(
            phase1_consistency, idxs
        )
        adaptive_metrics[f"adaptive_hint/{route_name}/final_in_target_rate"] = _in_target_rate(
            final_consistency, idxs
        )
        adaptive_metrics[f"adaptive_hint/{route_name}/phase1_target_distance_mean"] = (
            _target_distance_mean(phase1_consistency, idxs)
        )
        adaptive_metrics[f"adaptive_hint/{route_name}/final_target_distance_mean"] = (
            _target_distance_mean(final_consistency, idxs)
        )
        adaptive_metrics[f"adaptive_hint/{route_name}/target_distance_delta_mean"] = (
            _target_distance_delta_mean(idxs)
        )
        adaptive_metrics[f"adaptive_hint/{route_name}/target_distance_improved_rate"] = (
            _target_distance_improved_rate(idxs)
        )
        adaptive_metrics[f"adaptive_hint/{route_name}/consistency_increased_rate"] = (
            _consistency_increased_rate(idxs)
        )
        adaptive_metrics[f"adaptive_hint/{route_name}/consistency_decreased_rate"] = (
            _consistency_decreased_rate(idxs)
        )

    final.meta_info["adaptive_hint_metrics"] = adaptive_metrics
    return final, per_prompt_n
