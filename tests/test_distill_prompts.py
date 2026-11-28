"""CPU equivalence tests of the stage-4 student / teacher inputs (the same for every DISTILL_METHOD) against the
original code.

  * opse.common.prompts vs e2opsd/src/opsd_format.py: every kept function, on the 173 rows of the eval
    benchmarks (when downloaded: scripts/setup/download_eval_data.py, or OPSE_REF_DATA/verl; tests/_ref_data.py)
    and, when OPSE_REF_DATA holds it, on all 1600 rows of the reference run's training set
    verl/syn_hN/train.parquet (student messages of every data source flavour, teacher messages in every
    privileged-text mode), plus wrapped prompts and answer strings (boxed-answer extraction and grading).
  * the dataset hook (opse.distill.train.build_student_messages) vs src/self_distill_main.py
    _patched_rlhf_build_messages on the benchmark rows (and the syn_hN rows when available).
  * the teacher hook (opse.distill.train.compute_teacher_inputs) vs src/self_distill_main.py
    _compute_teacher_log_probs, with the real Qwen3-4B-Instruct-2507 tokenizer, on rollout batches of syn_hN rows
    (8 rows per problem, random responses with padding and no pad id inside the valid prefix, where the original's
    pad-id filter and the response_mask prefix agree): teacher input ids / attention mask / position ids, the four
    truncation statistics and the rendered teacher prompts, with the recipe budget (18432) and with small budgets
    that force left-truncation (including a budget smaller than a response).

    OO_ROOT=<original research code, not included> BASE_MODEL=<Qwen3-4B-Instruct-2507 dir> PYTHONPATH=$OPSE_ROOT:$VERL_DISTILL \
      python -m pytest -q tests/test_distill_prompts.py

Skipped when OO_ROOT is missing; the teacher test also needs OPSE_REF_DATA (tests/_ref_data.py) and the
tokenizer.
"""
import copy
import functools
import importlib.util
import os
import sys
from types import SimpleNamespace

import numpy as np

from _ref_data import eval_sets_dir, need_ref, ref

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OO_ROOT = os.environ.get("OO_ROOT", "")
OO_E2 = os.path.join(OO_ROOT, "e2opsd") if OO_ROOT else ""
SYN = ref("verl", "syn_hN", "train.parquet")
EVAL_SETS = ["amc23", "aime24", "aime25", "hmmt25"]
MODEL = os.environ.get("BASE_MODEL") or os.path.join(os.environ.get("MODEL_DIR", os.path.join(ROOT, "models")),
                                                      "Qwen3-4B-Instruct-2507")


def _skip(msg):
    try:
        import pytest
        pytest.skip(msg)
    except ImportError:
        print("SKIP:", msg)
        raise SystemExit(0)


def _need_oo():
    if not OO_E2 or not os.path.isdir(OO_E2):
        _skip("OO_ROOT not set")


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rows():
    """The syn_hN rows (OPSE_REF_DATA) and the eval benchmark rows (when downloaded); skip if neither exists."""
    import pandas as pd
    rows = [r for _, r in pd.read_parquet(SYN).iterrows()] if os.path.isfile(SYN) else []
    verl = eval_sets_dir()
    for ds in EVAL_SETS if verl else []:
        rows += [r for _, r in pd.read_parquet(os.path.join(verl, ds, "val.parquet")).iterrows()]
    if not rows:
        _skip("neither OPSE_REF_DATA/verl/syn_hN nor the eval sets (scripts/setup/download_eval_data.py)")
    return rows


_OO_MAIN = None


def _oo_main():
    """the original code's src.self_distill_main, imported after our veRL fork so it reuses the same (identical) modules."""
    global _OO_MAIN
    if _OO_MAIN is None:
        import opse.distill.train   # noqa: F401  (imports verl from third_party/verl_distill first)
        saved = list(sys.path)
        try:
            sys.path.insert(0, OO_E2)
            import src.self_distill_main as m
        finally:
            sys.path[:] = saved
        _OO_MAIN = m
    return _OO_MAIN


def test_prompts_module_matches_opsd_format():
    _need_oo()
    old = _load_file("oo_opsd_format", os.path.join(OO_E2, "src", "opsd_format.py"))
    from opse.common import prompts as new
    n = 0
    for r in _rows():
        problem, hint = r["extra_info"]["problem"], r["extra_info"].get("solution", "")
        gt = r["reward_model"]["ground_truth"]
        for ds in (r["data_source"], "syn_x", "aime24", "deepmath_filtered_level6_8", "", None):
            assert new.build_rollout_messages(problem, ds) == old.build_rollout_messages(problem, ds)
            for th in (False, True):
                assert new.build_rollout_prompt(problem, ds, th) == old.build_rollout_prompt(problem, ds, th)
        for th in (False, True):
            assert new.build_eval_rollout_prompt(problem, th) == old.build_eval_rollout_prompt(problem, th)
            assert new.build_train_rollout_prompt(problem, th) == old.build_train_rollout_prompt(problem, th)
        for wrapped in (problem, old.build_eval_rollout_prompt(problem), old.build_train_rollout_prompt(problem, True),
                        f"{old.LEGACY_DAPO_INSTRUCTION}\n\n{problem}", f"Problem: {problem}"):
            assert new.strip_legacy_math_prompt(wrapped) == old.strip_legacy_math_prompt(wrapped)
        modes = ["answer_only"] + (["solution_only", "hint", "solution_answer"] if hint else [])
        for mode in modes:
            assert new.build_teacher_messages(problem, gt, hint, mode) == old.build_teacher_messages(problem, gt, hint, mode)
            assert new.build_teacher_privileged_text(gt, hint, mode) == old.build_teacher_privileged_text(gt, hint, mode)
        n += 1
    for mode in ("solution+answer", "Solution-Answer", "answer", "hint_only", "solution", None, ""):
        assert new.normalize_privileged_text_mode(mode) == old.normalize_privileged_text_mode(mode)
    for bad in ("egt", "foo"):
        for mod in (new, old):
            try:
                mod.normalize_privileged_text_mode(bad)
                raise AssertionError(bad)
            except ValueError:
                pass
    answers = ["\\boxed{12}", "x \\boxed{\\frac{1}{2}} y \\boxed{3.0}", "\\boxed{ 1,000 }", "no box", "\\boxed{x^2",
               "\\boxed{90^\\circ}", "$\\boxed{-\\sqrt{2}}$", "\\boxed{\\left(1,2\\right)}", None, "\\boxed{}"]
    for a in answers:
        assert new.extract_boxed_answer(a) == old.extract_boxed_answer(a)
        for gt in ("12", "0.5", "1000", "\\frac{1}{2}", "90", "-\\sqrt{2}", "(1,2)", "3"):
            pred = new.extract_boxed_answer(a)
            assert new.grade_boxed_answer(pred, gt) == old.grade_boxed_answer(pred, gt), (a, gt)
    assert n == (1600 if os.path.isfile(SYN) else 0) + (173 if eval_sets_dir() else 0), n
    print(f"prompts: {n} rows identical")


def test_student_messages_hook_matches():
    _need_oo()
    from verl.utils.dataset.rl_dataset import RLHFDataset
    import opse.distill.train as T
    fork_original = RLHFDataset._build_messages
    oo = _oo_main()
    # both hooks wrap the unpatched fork method (importing the original code's module patched the class)
    oo._ORIGINAL_RLHF_BUILD_MESSAGES = fork_original
    T._ORIGINAL_RLHF_BUILD_MESSAGES = fork_original
    RLHFDataset._build_messages = fork_original
    fake = SimpleNamespace(prompt_key="prompt", image_key="images", video_key="videos", processor=None,
                           config={"thinking_system_prompt": False})
    n = 0
    for r in _rows():
        ex = r.to_dict()
        for variant in ("as_is", "no_problem"):
            e = copy.deepcopy(ex)
            if variant == "no_problem":       # fall back to the stored prompt
                e["extra_info"] = {k: v for k, v in e["extra_info"].items() if k != "problem"}
            got = T.build_student_messages(fake, copy.deepcopy(e))
            want = oo._patched_rlhf_build_messages(fake, copy.deepcopy(e))
            assert got == want, (variant, got, want)
            n += 1
    print(f"student messages: {n} rows identical")


def _fake_trainer(module_fns, tokenizer, budget):
    from omegaconf import OmegaConf
    cfg = OmegaConf.create({
        "actor_rollout_ref": {
            "actor": {"policy_loss": {"loss_mode": "e2opsd", "teacher_mode": "frozen"},
                      "ppo_max_token_len_per_gpu": budget},
            "rollout": {"n": 8, "custom": {"privileged_text_mode": "solution_only", "teacher_enable_thinking": False,
                                           "thinking_system_prompt": False, "egt": False}}},
        "data": {"apply_chat_template_kwargs": {"enable_thinking": False}, "max_prompt_length": 2048,
                 "max_response_length": 16384}})
    t = SimpleNamespace(config=cfg, tokenizer=tokenizer, global_steps=1)
    if module_fns is not None:
        t._extract_problems_answers_solutions = functools.partial(module_fns._extract_problems_answers_solutions, t)
    return t


def _batch(rows, tokenizer, seed, resp_len, long_rows=()):
    import torch
    from verl.protocol import DataProto
    from opse.common.prompts import build_rollout_messages
    rng = np.random.default_rng(seed)
    pad = tokenizer.pad_token_id
    n = 8
    B = len(rows) * n
    responses = torch.full((B, resp_len), pad, dtype=torch.long)
    response_mask = torch.zeros((B, resp_len), dtype=torch.long)
    for i in range(B):
        L = resp_len if i in long_rows else int(rng.integers(0, resp_len))
        responses[i, :L] = torch.from_numpy(rng.integers(0, 150000, size=L))
        response_mask[i, :L] = 1
    rep = [r for r in rows for _ in range(n)]
    non_tensors = {
        "raw_prompt": np.array([build_rollout_messages(r["extra_info"]["problem"], r["data_source"]) for r in rep],
                               dtype=object),
        "reward_model": np.array([dict(r["reward_model"]) for r in rep], dtype=object),
        "extra_info": np.array([dict(r["extra_info"]) for r in rep], dtype=object),
    }
    return DataProto.from_dict(tensors={"responses": responses, "response_mask": response_mask},
                               non_tensors=non_tensors)


def test_teacher_inputs_hook_matches():
    _need_oo()
    need_ref(SYN, skip=_skip)
    if not os.path.isfile(os.path.join(MODEL, "tokenizer_config.json")):
        _skip(f"tokenizer not found at {MODEL}")
    import pandas as pd
    import torch
    from transformers import AutoTokenizer
    import opse.distill.train as T
    oo = _oo_main()
    tok = AutoTokenizer.from_pretrained(MODEL)
    df = pd.read_parquet(SYN)
    rows = [r for _, r in df.iterrows()]
    checked = 0
    for budget, resp_len, chunk, long_rows in ((18432, 600, 20, ()), (1200, 900, 8, (3, 17)), (700, 900, 4, (0, 5))):
        for start in range(0, 160 if budget == 18432 else 40, chunk):
            part = rows[start:start + chunk]
            b_old = _batch(part, tok, start, resp_len, long_rows)
            b_new = _batch(part, tok, start, resp_len, long_rows)
            t_old = _fake_trainer(oo, tok, budget)
            t_new = _fake_trainer(None, tok, budget)
            out_old = oo._compute_teacher_log_probs(t_old, b_old)
            out_new = T.compute_teacher_inputs(t_new, b_new)
            for k in ("teacher_input_ids", "teacher_attention_mask", "teacher_position_ids"):
                assert torch.equal(out_old.batch[k], out_new.batch[k]), (budget, start, k)
            for k in ("teacher_prompt_truncated", "teacher_prompt_truncated_tokens",
                      "teacher_prompt_tokens_before_trunc", "teacher_prompt_tokens_after_trunc"):
                a, b = b_old.non_tensor_batch[k], b_new.non_tensor_batch[k]
                assert a.dtype == b.dtype and np.array_equal(a, b), (budget, start, k)
            for k in ("privileged_texts", "teacher_prompts", "effective_modes"):
                assert t_old._aligned_teacher_rollout_details[k] == t_new._aligned_teacher_rollout_details[k], k
            if budget < 18432:
                assert b_new.non_tensor_batch["teacher_prompt_truncated"].sum() > 0
            checked += len(b_new)
    print(f"teacher inputs: {checked} rollout rows identical")


if __name__ == "__main__":
    test_prompts_module_matches_opsd_format()
    test_student_messages_hook_matches()
    test_teacher_inputs_hook_matches()
    print("OK")
