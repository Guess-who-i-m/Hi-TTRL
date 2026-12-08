# Copyright 2025 TTRL Team (https://arxiv.org/abs/2504.16084)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import math
from typing import List
from collections import Counter
import torch
import numpy as np
from tensordict import TensorDict
from verl.utils.reward_score.ttrl_math import extract_answer, simplify_expression_string, grade

def select_top_k_per_prompt(data, n_votes_per_prompt, n_samples_per_prompt):
    """
    Select the first k rollouts per prompt, used for TTRL downsampling.
    """
    assert len(data) % n_votes_per_prompt == 0, "data length must be divisible by n_votes_per_prompt"
    num_prompts = len(data) // n_votes_per_prompt

    selected_indices = []
    for i in range(num_prompts):
        start = i * n_votes_per_prompt
        selected_indices.extend(range(start, start + n_samples_per_prompt))

    return data[selected_indices]


def select_top_k_per_prompt_variable(data, per_prompt_n: list, n_samples_per_prompt: int):
    """Select the first ``n_samples_per_prompt`` rows from each variable-sized
    per-prompt group. Prompts whose group size is smaller than
    ``n_samples_per_prompt`` keep all their rows.
    """
    selected_indices = []
    offset = 0
    for n in per_prompt_n:
        k = min(n, n_samples_per_prompt)
        selected_indices.extend(range(offset, offset + k))
        offset += n
    return data[selected_indices]


def repeat_variable(data, per_prompt_n: list, interleave=True):
    """Repeat each row of *data* by the corresponding count in *per_prompt_n*.

    ``data`` has one row per prompt.  The output has ``sum(per_prompt_n)`` rows,
    where prompt *i* is repeated ``per_prompt_n[i]`` times (interleaved).
    """
    assert len(data) == len(per_prompt_n)
    repeat_counts = torch.tensor(per_prompt_n, dtype=torch.long)

    if data.batch is not None:
        repeated_tensors = {
            key: tensor.repeat_interleave(repeat_counts, dim=0)
            for key, tensor in data.batch.items()
        }
        total = int(repeat_counts.sum().item())
        repeated_batch = TensorDict(
            source=repeated_tensors,
            batch_size=(total,),
        )
    else:
        repeated_batch = None

    repeated_non_tensor_batch = {}
    for key, val in data.non_tensor_batch.items():
        repeated_non_tensor_batch[key] = np.repeat(
            val, [int(c) for c in per_prompt_n], axis=0
        )

    from verl.protocol import DataProto
    return DataProto(
        batch=repeated_batch,
        non_tensor_batch=repeated_non_tensor_batch,
        meta_info=data.meta_info,
    )


# === Ground Truth Manipulation ===


def apply_original_gt(batch):
    """
    Apply the original ground truth to the batch.
    """
    for i in range(len(batch)):
        data_item = batch[i]
        original_gt = data_item.non_tensor_batch["reward_model"]["original_gt"]
        data_item.non_tensor_batch["reward_model"]["ground_truth"] = original_gt

    return batch


def apply_ttrl_gt(batch, gen_batch_output, n, tokenizer):
    """
    Apply the majority vote ground truth to the batch.
    """
    assert len(gen_batch_output) % n == 0, "gen_batch_output length must be divisible by n"
    num_prompts = len(gen_batch_output) // n
    assert len(batch) == num_prompts, "batch length must be equal to the number of prompts"

    model_outputs = []  
    for i in range(num_prompts):
        start = i * n
        for j in range(n):
            data_item = gen_batch_output[start + j]
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]
            response_str = tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            model_outputs.append(response_str)

    majority_gt_list, majority_ratio_list = _batch_majority_vote(model_outputs, n)
    
    assert len(batch) == len(majority_gt_list), "batch length must be equal to the number of model outputs"
    
    for i in range(num_prompts):
        data_item = batch[i]
        original_gt = data_item.non_tensor_batch["reward_model"]["ground_truth"]
        data_item.non_tensor_batch["reward_model"]["ground_truth"] = majority_gt_list[i]
        data_item.non_tensor_batch["reward_model"]["majority_gt"] = majority_gt_list[i]
        data_item.non_tensor_batch["reward_model"]["original_gt"] = original_gt

    batch.non_tensor_batch["majority_ratio_list"] = np.array(majority_ratio_list, dtype=float)
    return batch


def apply_ttrl_gt_variable(batch, gen_batch_output, per_prompt_n: list, tokenizer):
    """Variable per-prompt version of apply_ttrl_gt.

    ``batch`` has one row per prompt. ``gen_batch_output`` has variable rows
    per prompt as given by ``per_prompt_n``.  Computes per-prompt majority
    vote across all rollout samples for that prompt.
    """
    num_prompts = len(per_prompt_n)
    assert len(batch) == num_prompts
    assert len(gen_batch_output) == sum(per_prompt_n)

    majority_gt_list = []
    majority_ratio_list = []
    offset = 0
    for i in range(num_prompts):
        n = per_prompt_n[i]
        prompt_outputs = []
        for j in range(n):
            data_item = gen_batch_output[offset + j]
            prompt_ids = data_item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            response_ids = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]
            response_str = tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            prompt_outputs.append(response_str)
        prompt_majority_gt, prompt_majority_ratio = _majority_vote(prompt_outputs)
        majority_gt_list.append(prompt_majority_gt)
        majority_ratio_list.append(prompt_majority_ratio)
        offset += n

    for i in range(num_prompts):
        data_item = batch[i]
        original_gt = data_item.non_tensor_batch["reward_model"]["ground_truth"]
        data_item.non_tensor_batch["reward_model"]["ground_truth"] = majority_gt_list[i]
        data_item.non_tensor_batch["reward_model"]["majority_gt"] = majority_gt_list[i]
        data_item.non_tensor_batch["reward_model"]["original_gt"] = original_gt

    # Store per-prompt ratios (one entry per prompt). After the variable
    # repeat, this will be expanded to match the row count of gen_batch_output.
    batch.non_tensor_batch["majority_ratio_list"] = np.array(majority_ratio_list, dtype=float)
    return batch


def _batch_majority_vote(model_outputs: List[str], n: int) -> tuple[List[str], List[float]]:
    """
    Used to generate the ground truth for TTRL.
    Input:
        model_outputs: list of str
        n: int
    Output:
        majority_gt_list: list of str
        majority_ratio_list: list of float
    """
    majority_gt_list = []
    majority_ratio_list = []
    assert len(model_outputs) % n == 0
    n_prompts = len(model_outputs) // n
    for i in range(n_prompts):
        prompt_outputs = model_outputs[i * n:(i + 1) * n]
        prompt_majority_gt, prompt_majority_ratio = _majority_vote(prompt_outputs)
        majority_gt_list.append(prompt_majority_gt)
        majority_ratio_list.append(prompt_majority_ratio)
        
    return majority_gt_list, majority_ratio_list


def _majority_vote(model_outputs: List[str]) -> tuple[str, float]:
    assert len(model_outputs) > 0
    model_answers = [extract_answer(generated_text) for generated_text in model_outputs]
    model_answers = [answer for answer in model_answers if answer is not None]
    model_answers = [simplify_expression_string(answer) for answer in model_answers]
    if len(model_answers) == 0:
        return "None", 0.0
    
    counter = Counter(model_answers)
    
    majority_answer, majority_count = counter.most_common(1)[0]
    majority_ratio = majority_count / len(model_outputs)
    
    return majority_answer, majority_ratio


# === Metrics Computation ===


def compute_ttrl_metrics(batch, n):
    """
    Compute the TTRL metrics.
    """
    assert len(batch) % n == 0, "batch length must be divisible by n"
    num_prompts = len(batch) // n

    # Sort the batch by the ID
    idx = sorted(range(len(batch)), key=lambda x: batch[x].non_tensor_batch["extra_info"]["index"])

    majority_reward = []
    gt_reward = []
    majority_label = []
    gt_label = []

    for i in range(len(batch)):
        data_item = batch[idx[i]]
        majority_reward.append(data_item.batch["token_level_scores"].sum().item())
        gt_reward.append(data_item.batch["token_level_scores_original"].sum().item())
        majority_label.append(data_item.non_tensor_batch["reward_model"]["majority_gt"])
        gt_label.append(data_item.non_tensor_batch["reward_model"]["original_gt"]) 

    ttrl_metrics = _batch_compute_ttrl_metrics(majority_reward, gt_reward, majority_label, gt_label, n=n)
    majority_ratio_list = batch.non_tensor_batch["majority_ratio_list"]
    majority_ratio = sum(majority_ratio_list) / len(majority_ratio_list)
    ttrl_metrics["majority_ratio"] = majority_ratio

    return ttrl_metrics


def compute_ttrl_metrics_variable(batch, per_prompt_n: list):
    """Variable per-prompt version of compute_ttrl_metrics."""
    assert len(batch) == sum(per_prompt_n)

    idx = sorted(range(len(batch)), key=lambda x: batch[x].non_tensor_batch["extra_info"]["index"])

    majority_reward = []
    gt_reward = []
    majority_label = []
    gt_label = []
    sorted_indices_vals = []  # the index value for each sorted row

    for i in range(len(batch)):
        data_item = batch[idx[i]]
        majority_reward.append(data_item.batch["token_level_scores"].sum().item())
        gt_reward.append(data_item.batch["token_level_scores_original"].sum().item())
        majority_label.append(data_item.non_tensor_batch["reward_model"]["majority_gt"])
        gt_label.append(data_item.non_tensor_batch["reward_model"]["original_gt"])
        sorted_indices_vals.append(data_item.non_tensor_batch["extra_info"]["index"])

    # Derive per-prompt group sizes from the sorted index values (not from
    # the original per_prompt_n order, which may differ from index order).
    sorted_per_prompt_n = []
    cur_idx = None
    cur_count = 0
    for v in sorted_indices_vals:
        if v != cur_idx:
            if cur_idx is not None:
                sorted_per_prompt_n.append(cur_count)
            cur_idx = v
            cur_count = 1
        else:
            cur_count += 1
    sorted_per_prompt_n.append(cur_count)
    assert sum(sorted_per_prompt_n) == len(batch)
    assert sorted(sorted_per_prompt_n) == sorted(per_prompt_n)

    ttrl_metrics = _batch_compute_ttrl_metrics_variable(
        majority_reward, gt_reward, majority_label, gt_label, sorted_per_prompt_n,
    )
    majority_ratio_list = batch.non_tensor_batch["majority_ratio_list"]
    # majority_ratio_list has one entry per row (after repeat). Pick one per
    # unique prompt by walking per_prompt_n in original order.
    offset = 0
    ratios = []
    for n in per_prompt_n:
        ratios.append(majority_ratio_list[offset])
        offset += n
    ttrl_metrics["majority_ratio"] = sum(ratios) / len(ratios)

    return ttrl_metrics


def _safe_mean(values):
    return float(np.mean(values)) if len(values) > 0 else 0.0


def _safe_max(values):
    return float(np.max(values)) if len(values) > 0 else 0.0


def _safe_min(values):
    return float(np.min(values)) if len(values) > 0 else 0.0


def _safe_percentile(values, q):
    return float(np.percentile(values, q)) if len(values) > 0 else 0.0


def _safe_rate(mask):
    return float(np.mean(mask.astype(np.float32))) if len(mask) > 0 else 0.0


def _safe_grade(label, gt_label):
    if label is None or gt_label is None:
        return False
    try:
        return bool(grade(str(label), str(gt_label)))
    except Exception:
        return False


def _add_row_slice_metrics(metrics, prefix, mask, seq_adv, adv_mass, gt_correct, pseudo_positive, suppressed_correct, wrong_promoted):
    if not np.any(mask):
        metrics[f"{prefix}/row_count"] = 0.0
        return
    local_adv = seq_adv[mask]
    local_adv_abs = np.abs(local_adv)
    local_mass_abs = adv_mass[mask]
    metrics[f"{prefix}/row_count"] = float(np.sum(mask))
    metrics[f"{prefix}/gt_acc"] = _safe_rate(gt_correct[mask])
    metrics[f"{prefix}/pseudo_positive_rate"] = _safe_rate(pseudo_positive[mask])
    metrics[f"{prefix}/adv_mean"] = _safe_mean(local_adv)
    metrics[f"{prefix}/adv_min"] = _safe_min(local_adv)
    metrics[f"{prefix}/adv_max"] = _safe_max(local_adv)
    metrics[f"{prefix}/adv_abs_mean"] = _safe_mean(local_adv_abs)
    metrics[f"{prefix}/adv_abs_max"] = _safe_max(local_adv_abs)
    metrics[f"{prefix}/adv_mass_abs_mean"] = _safe_mean(local_mass_abs)
    metrics[f"{prefix}/adv_mass_abs_max"] = _safe_max(local_mass_abs)
    metrics[f"{prefix}/suppressed_correct_rate"] = _safe_rate(suppressed_correct[mask])
    metrics[f"{prefix}/wrong_promoted_rate"] = _safe_rate(wrong_promoted[mask])


def _plain_ttrl_routes(majority_ratio, low_threshold, high_threshold):
    routes = np.full(len(majority_ratio), "mid", dtype=object)
    routes[majority_ratio < low_threshold] = "low"
    routes[majority_ratio > high_threshold] = "high"
    return routes


def _majority_labels_from_reward_model(batch):
    labels = []
    reward_models = batch.non_tensor_batch.get("reward_model", None)
    for i in range(len(batch)):
        reward_model = reward_models[i] if reward_models is not None else {}
        if isinstance(reward_model, dict):
            labels.append(reward_model.get("majority_gt", ""))
        else:
            labels.append("")
    return np.array(labels, dtype=object)


def compute_ttrl_diagnostic_metrics(batch, low_threshold=0.25, high_threshold=0.75):
    """Diagnostics for the TTRL pseudo-label failure modes.

    These metrics use sequence-level advantage as a cheap gradient proxy. For
    GRPO outcome rewards, this is exactly the scalar coefficient applied to
    every valid response token; ``adv_mass_abs`` additionally tracks the total
    absolute token weight of each sequence.
    """
    required_tensor = {"advantages", "token_level_scores", "token_level_scores_original"}
    if not required_tensor.issubset(set(batch.batch.keys())):
        return {}

    is_adaptive_diag = {"ttrl_route", "ttrl_phase", "ttrl_phase1_consistency"}.issubset(
        set(batch.non_tensor_batch.keys())
    )
    if is_adaptive_diag:
        routes = np.asarray(batch.non_tensor_batch["ttrl_route"], dtype=object)
        phases = np.asarray(batch.non_tensor_batch["ttrl_phase"], dtype=object)
        phase1_consistency = np.asarray(batch.non_tensor_batch["ttrl_phase1_consistency"], dtype=np.float32)
        phase1_majority = np.asarray(
            batch.non_tensor_batch.get("ttrl_phase1_majority_gt", np.array([""] * len(routes))),
            dtype=object,
        )
        route_names = ("normal", "low", "high")
    else:
        if "majority_ratio_list" not in batch.non_tensor_batch:
            return {}
        phase1_consistency = np.asarray(batch.non_tensor_batch["majority_ratio_list"], dtype=np.float32)
        routes = _plain_ttrl_routes(phase1_consistency, low_threshold, high_threshold)
        phases = np.array(["plain"] * len(routes), dtype=object)
        phase1_majority = _majority_labels_from_reward_model(batch)
        route_names = ("low", "mid", "high")

    uids = np.asarray(batch.non_tensor_batch.get("uid", np.arange(len(routes))), dtype=object)

    pseudo_rewards = batch.batch["token_level_scores"].sum(-1).detach().float().cpu().numpy()
    gt_rewards = batch.batch["token_level_scores_original"].sum(-1).detach().float().cpu().numpy()
    response_mask = batch.batch.get("response_mask")
    if response_mask is None:
        response_length = batch.batch["responses"].shape[-1]
        response_mask = batch.batch["attention_mask"][:, -response_length:]
    response_mask = response_mask.float()
    valid_lengths = response_mask.sum(-1).clamp_min(1.0)
    advantages = batch.batch["advantages"].detach().float()
    seq_adv = ((advantages * response_mask).sum(-1) / valid_lengths).cpu().numpy()
    adv_mass = (advantages.abs() * response_mask).sum(-1).cpu().numpy()

    gt_correct = gt_rewards > 0.0
    pseudo_positive = pseudo_rewards > 0.0
    suppressed_correct = gt_correct & (~pseudo_positive) & (seq_adv < 0.0)
    wrong_promoted = (~gt_correct) & pseudo_positive & (seq_adv > 0.0)

    metrics = {
        "ttrl_diag/row_count": float(len(routes)),
        "ttrl_diag/gt_acc": _safe_rate(gt_correct),
        "ttrl_diag/pseudo_positive_rate": _safe_rate(pseudo_positive),
        "ttrl_diag/adv/mean": _safe_mean(seq_adv),
        "ttrl_diag/adv/min": _safe_min(seq_adv),
        "ttrl_diag/adv/max": _safe_max(seq_adv),
        "ttrl_diag/adv_abs/mean": _safe_mean(np.abs(seq_adv)),
        "ttrl_diag/adv_abs/p95": _safe_percentile(np.abs(seq_adv), 95),
        "ttrl_diag/adv_abs/max": _safe_max(np.abs(seq_adv)),
        "ttrl_diag/adv_mass_abs/mean": _safe_mean(adv_mass),
        "ttrl_diag/adv_mass_abs/p95": _safe_percentile(adv_mass, 95),
        "ttrl_diag/adv_mass_abs/max": _safe_max(adv_mass),
        "ttrl_diag/suppressed_correct/count": float(np.sum(suppressed_correct)),
        "ttrl_diag/suppressed_correct/rate": _safe_rate(suppressed_correct),
        "ttrl_diag/suppressed_correct/adv_mean": _safe_mean(seq_adv[suppressed_correct]),
        "ttrl_diag/suppressed_correct/adv_abs_max": _safe_max(np.abs(seq_adv[suppressed_correct])),
        "ttrl_diag/wrong_promoted/count": float(np.sum(wrong_promoted)),
        "ttrl_diag/wrong_promoted/rate": _safe_rate(wrong_promoted),
        "ttrl_diag/wrong_promoted/adv_mean": _safe_mean(seq_adv[wrong_promoted]),
        "ttrl_diag/wrong_promoted/adv_abs_max": _safe_max(np.abs(seq_adv[wrong_promoted])),
    }

    k = max(1, int(math.ceil(0.05 * len(routes)))) if len(routes) else 0
    if k > 0:
        top_idx = np.argsort(-np.abs(seq_adv))[:k]
        top_mask = np.zeros(len(routes), dtype=bool)
        top_mask[top_idx] = True
        metrics["ttrl_diag/extreme_top5/row_count"] = float(k)
        metrics["ttrl_diag/extreme_top5/gt_acc"] = _safe_rate(gt_correct[top_mask])
        metrics["ttrl_diag/extreme_top5/suppressed_correct_frac"] = _safe_rate(suppressed_correct[top_mask])
        metrics["ttrl_diag/extreme_top5/wrong_promoted_frac"] = _safe_rate(wrong_promoted[top_mask])
        metrics["ttrl_diag/extreme_top5/low_route_frac"] = _safe_rate((routes[top_mask] == "low"))
        metrics["ttrl_diag/extreme_top5/mid_route_frac"] = _safe_rate((routes[top_mask] == "mid"))
        metrics["ttrl_diag/extreme_top5/normal_route_frac"] = _safe_rate((routes[top_mask] == "normal"))
        metrics["ttrl_diag/extreme_top5/high_route_frac"] = _safe_rate((routes[top_mask] == "high"))

    for route in route_names:
        mask = routes == route
        _add_row_slice_metrics(
            metrics,
            f"ttrl_diag/route/{route}",
            mask,
            seq_adv,
            adv_mass,
            gt_correct,
            pseudo_positive,
            suppressed_correct,
            wrong_promoted,
        )
        if np.any(mask):
            metrics[f"ttrl_diag/route/{route}/consistency_mean"] = _safe_mean(phase1_consistency[mask])
            if is_adaptive_diag:
                metrics[f"ttrl_diag/route/{route}/phase1_consistency_mean"] = _safe_mean(
                    phase1_consistency[mask]
                )

    for phase in ("phase1", "phase2_low", "phase2_high", "plain"):
        mask = phases == phase
        _add_row_slice_metrics(
            metrics,
            f"ttrl_diag/phase/{phase}",
            mask,
            seq_adv,
            adv_mass,
            gt_correct,
            pseudo_positive,
            suppressed_correct,
            wrong_promoted,
        )

    prompt_records = []
    uid_to_rows = {}
    for row_idx, uid in enumerate(uids):
        uid_to_rows.setdefault(uid, []).append(row_idx)

    reward_models = batch.non_tensor_batch.get("reward_model", None)
    for rows in uid_to_rows.values():
        first = rows[0]
        reward_model = reward_models[first] if reward_models is not None else {}
        majority_gt = reward_model.get("majority_gt", "") if isinstance(reward_model, dict) else ""
        original_gt = reward_model.get("original_gt", "") if isinstance(reward_model, dict) else ""
        route = str(routes[first])
        row_arr = np.asarray(rows, dtype=np.int64)
        phase1_mask = phases[row_arr] == "phase1"
        plain_mask = phases[row_arr] == "plain"
        phase2_mask = np.char.startswith(phases[row_arr].astype(str), "phase2")
        base_mask = phase1_mask if np.any(phase1_mask) else plain_mask

        phase1_acc = _safe_rate(gt_correct[row_arr][base_mask])
        phase2_acc = _safe_rate(gt_correct[row_arr][phase2_mask])
        final_majority_correct = _safe_grade(majority_gt, original_gt)
        phase1_majority_correct = _safe_grade(phase1_majority[first], original_gt)
        prompt_records.append(
            {
                "route": route,
                "triggered": route != "normal",
                "phase1_majority_correct": phase1_majority_correct,
                "final_majority_correct": final_majority_correct,
                "has_correct_sample": bool(np.any(gt_correct[row_arr])),
                "has_suppressed_correct": bool(np.any(suppressed_correct[row_arr])),
                "has_wrong_promoted": bool(np.any(wrong_promoted[row_arr])),
                "phase1_gt_acc": phase1_acc,
                "phase2_gt_acc": phase2_acc,
                "phase2_minus_phase1_gt_acc": phase2_acc - phase1_acc if np.any(phase2_mask) else 0.0,
                "phase1_consistency": float(phase1_consistency[first]),
            }
        )

    if prompt_records:
        final_correct = np.array([r["final_majority_correct"] for r in prompt_records], dtype=bool)
        phase1_correct = np.array([r["phase1_majority_correct"] for r in prompt_records], dtype=bool)
        triggered = np.array([r["triggered"] for r in prompt_records], dtype=bool)
        has_suppressed = np.array([r["has_suppressed_correct"] for r in prompt_records], dtype=bool)
        has_wrong_promoted = np.array([r["has_wrong_promoted"] for r in prompt_records], dtype=bool)
        deltas = np.array([r["phase2_minus_phase1_gt_acc"] for r in prompt_records], dtype=np.float32)
        metrics["ttrl_diag/prompt/count"] = float(len(prompt_records))
        metrics["ttrl_diag/prompt/final_majority_label_acc"] = _safe_rate(final_correct)
        metrics["ttrl_diag/prompt/phase1_majority_label_acc"] = _safe_rate(phase1_correct)
        metrics["ttrl_diag/prompt/has_suppressed_correct_rate"] = _safe_rate(has_suppressed)
        metrics["ttrl_diag/prompt/has_wrong_promoted_rate"] = _safe_rate(has_wrong_promoted)
        if is_adaptive_diag:
            metrics["ttrl_diag/hint/fixed_majority_label_rate"] = _safe_rate(
                (~phase1_correct[triggered]) & final_correct[triggered]
            )
            metrics["ttrl_diag/hint/broke_majority_label_rate"] = _safe_rate(
                phase1_correct[triggered] & (~final_correct[triggered])
            )
            metrics["ttrl_diag/hint/phase2_minus_phase1_gt_acc_mean"] = _safe_mean(deltas[triggered])

        for route in route_names:
            route_mask = np.array([r["route"] == route for r in prompt_records], dtype=bool)
            if not np.any(route_mask):
                metrics[f"ttrl_diag/prompt/{route}/count"] = 0.0
                if is_adaptive_diag:
                    metrics[f"ttrl_diag/hint/{route}/fixed_majority_label_rate"] = 0.0
                    metrics[f"ttrl_diag/hint/{route}/broke_majority_label_rate"] = 0.0
                continue
            metrics[f"ttrl_diag/prompt/{route}/count"] = float(np.sum(route_mask))
            metrics[f"ttrl_diag/prompt/{route}/final_majority_label_acc"] = _safe_rate(final_correct[route_mask])
            metrics[f"ttrl_diag/prompt/{route}/phase1_majority_label_acc"] = _safe_rate(phase1_correct[route_mask])
            metrics[f"ttrl_diag/prompt/{route}/has_suppressed_correct_rate"] = _safe_rate(has_suppressed[route_mask])
            metrics[f"ttrl_diag/prompt/{route}/has_wrong_promoted_rate"] = _safe_rate(has_wrong_promoted[route_mask])
            metrics[f"ttrl_diag/prompt/{route}/phase2_minus_phase1_gt_acc_mean"] = _safe_mean(deltas[route_mask])
            if is_adaptive_diag:
                metrics[f"ttrl_diag/hint/{route}/fixed_majority_label_rate"] = _safe_rate(
                    (~phase1_correct[route_mask]) & final_correct[route_mask]
                )
                metrics[f"ttrl_diag/hint/{route}/broke_majority_label_rate"] = _safe_rate(
                    phase1_correct[route_mask] & (~final_correct[route_mask])
                )

    return metrics


def _batch_compute_ttrl_metrics_variable(
    majority_reward, gt_reward, majority_label, gt_label, per_prompt_n: list,
):
    """Variable per-prompt version of _batch_compute_ttrl_metrics."""
    num_prompts = len(per_prompt_n)
    ttrl_metrics = []
    offset = 0
    for i in range(num_prompts):
        n = per_prompt_n[i]
        prompt_majority_reward = majority_reward[offset:offset + n]
        prompt_gt_reward = gt_reward[offset:offset + n]
        prompt_majority_label = majority_label[offset:offset + n]
        prompt_gt_label = gt_label[offset:offset + n]

        assert Counter(prompt_majority_label).most_common(1)[0][1] == n
        assert Counter(prompt_gt_label).most_common(1)[0][1] == n

        ttrl_metric = _prompt_compute_ttrl_metrics(
            prompt_majority_reward, prompt_gt_reward,
            prompt_majority_label[0], prompt_gt_label[0],
        )
        ttrl_metrics.append(ttrl_metric)
        offset += n

    # Collect keys common to all prompts (excludes pass@N which varies with N).
    common_keys = [k for k in ttrl_metrics[0] if not k.startswith("pass@")]
    result = {k: sum(d[k] for d in ttrl_metrics) / len(ttrl_metrics) for k in common_keys}

    # Average pass@N separately per unique N value.
    from collections import defaultdict
    pass_buckets = defaultdict(list)
    for d in ttrl_metrics:
        for k, v in d.items():
            if k.startswith("pass@"):
                pass_buckets[k].append(v)
    for k, vals in pass_buckets.items():
        result[k] = sum(vals) / len(vals)

    return result


def _batch_compute_ttrl_metrics(
    majority_reward: List[float],
    gt_reward: List[float],
    majority_label: List[str],
    gt_label: List[str],
    n: int,
):
    """
    Compute the TTRL metrics for batch inputs.
    """
    assert len(majority_reward) == len(gt_reward) == len(majority_label) == len(gt_label)
    assert len(majority_reward) % n == 0
    n_prompts = len(majority_reward) // n
    ttrl_metrics = []
    for i in range(n_prompts):
        prompt_majority_reward = majority_reward[i * n:(i + 1) * n]
        prompt_gt_reward = gt_reward[i * n:(i + 1) * n]
        prompt_majority_label = majority_label[i * n:(i + 1) * n]
        prompt_gt_label = gt_label[i * n:(i + 1) * n]

        assert Counter(prompt_majority_label).most_common(1)[0][1] == n
        assert Counter(prompt_gt_label).most_common(1)[0][1] == n

        prompt_majority_label = prompt_majority_label[0]
        prompt_gt_label = prompt_gt_label[0]

        ttrl_metric = _prompt_compute_ttrl_metrics(prompt_majority_reward, prompt_gt_reward, prompt_majority_label, prompt_gt_label)
        ttrl_metrics.append(ttrl_metric)

    # Compute the average metrics
    ttrl_metrics = {k: sum(d[k] for d in ttrl_metrics) / len(ttrl_metrics) for k in ttrl_metrics[0]}

    return ttrl_metrics

def _prompt_compute_ttrl_metrics(
    majority_reward: List[float],
    gt_reward: List[float],
    majority_label: str,
    gt_label: str,
    ):    
    assert len(majority_reward) == len(gt_reward)

    hit_rate = 1.0 if grade(majority_label, gt_label) else 0.0    
    rewards_hit_rate = 0
    for estimate_reward, true_reward in zip(majority_reward, gt_reward):
        if estimate_reward == true_reward:
            rewards_hit_rate += 1
    rewards_hit_rate = rewards_hit_rate / len(majority_reward)
    
    ttrl_metric = {
        "label_accuracy": hit_rate,
        "reward_accuracy": rewards_hit_rate,
        "majority_voting_reward": sum(majority_reward) / len(majority_reward),
        "ground_truth_reward": sum(gt_reward) / len(gt_reward),
        f"pass@{len(majority_reward)}": 1.0 if sum(gt_reward) >= 1 else 0.0,
    }
    return ttrl_metric
