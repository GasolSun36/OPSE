# Modifications to veRL

This directory is a modified copy of [veRL](https://github.com/volcengine/verl) (now
[verl-project/verl](https://github.com/verl-project/verl)), licensed under the Apache License 2.0 (see
[LICENSE](LICENSE) and [Notice.txt](Notice.txt)). It is used by the OPSE generator RL (GRPO) and is never
installed: the scripts put it on `PYTHONPATH`.

It reached OPSE in two steps:

1. **OPD.** The copy of veRL distributed with *Rethinking On-Policy Distillation of Large Language Models:
   Phenomenology, Mechanism, and Recipe* ([github.com/thunlp/OPD](https://github.com/thunlp/OPD), now
   [Thinking-Space/Rethinking-OPD](https://github.com/Thinking-Space/Rethinking-OPD); arXiv:2604.13016), directory
   `verl/`. That repository has no top-level license file; its `verl/` directory carries veRL's Apache-2.0
   `LICENSE` and `Notice.txt`, reproduced here unchanged.
2. **OPSE.** The OPD copy plus a few local changes made in the OPSE research code (listed below).

## Upstream base

- `verl/version/version` reads `0.7.0.dev`, and the OPD README says "based on verl (v0.7.0)". The code is
  **not** the `v0.7.0` release tag (2026-01-05): it is a development snapshot of veRL `main`.
- Matching git blob hashes of every file under `verl/` against each upstream commit between `v0.6.0` and
  `v0.7.0` gives the best match at commit
  [`9f32d4f2dc0586cb473cca05359a3410acecc2fb`](https://github.com/volcengine/verl/commit/9f32d4f2dc0586cb473cca05359a3410acecc2fb)
  ("Clear up the deepeyes README (#4076)", 2025-11-11). Its parent `0eb50ec4` (2025-11-10) only differs outside
  `verl/` and matches equally well; the next commit on `main` (`2dcf316f`) matches worse. At this commit 322 of the
  351 files under `verl/` are byte-identical to upstream, 23 differ, 6 are added and none is missing.
- The top-level `LICENSE`, `Notice.txt`, `README.md`, `pyproject.toml`, `setup.py`, `requirements.txt` and
  `requirements-cuda.txt` are byte-identical to that commit. Upstream's `docs/`, `examples/`, `recipe/`, `tests/`,
  `scripts/`, `docker/` and other top-level files were not vendored.
- Every commit of the OPD repository (2026-04-15 to 2026-11-08) has the same `verl/verl` tree. Diffing it against
  this copy attributes each change below to OPD or to OPSE.

No git or pip metadata (`.git`, `*.egg-info`, `PKG-INFO`) was present in the copy we started from. The result
above was obtained by hashing files against the upstream git history. It agrees with the Ask-to-Distill code
release, which vendors the same OPD copy and records it as veRL `0eb50ec4a33c` via Rethinking-OPD `ac26e38d6f15`.

## Changes made in OPD

Each file carries the notice
`Modified in the OPD project (https://github.com/thunlp/OPD) on top of veRL; vendored into OPSE.`
(or `Added in ...` for new files). They are unchanged from OPD except for that comment.

Modified. Most of these changes implement top-k on-policy distillation: teacher and student top-k log-probs,
overlap metrics, 3-D advantages and reward weighting.

- `verl/trainer/ppo/core_algos.py`, `verl/trainer/ppo/metric_utils.py`, `verl/trainer/ppo/ray_trainer.py`
  (also changed in OPSE), `verl/workers/actor/dp_actor.py` (also changed in OPSE),
  `verl/workers/fsdp_workers.py` (also changed in OPSE), `verl/utils/torch_functional.py`,
  `verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py`, `verl/workers/reward_manager/naive.py`,
  `verl/protocol.py` (adds a debug printout in `DataProto.concat`)
- `verl/trainer/config/ppo_trainer.yaml`, `verl/trainer/config/rollout/rollout.yaml`,
  `verl/workers/config/rollout.py` (also changed in OPSE): distillation config fields
- `verl/trainer/config/algorithm.py`: `grpo_outcome_weight`
- `verl/workers/config/model.py`: `dtype` field
- `verl/trainer/config/sft_trainer.yaml`: default logger `swanlab` instead of `wandb`
- `verl/utils/seqlen_balancing.py`: `restore_dynamic_batch` index check and docstring
- `verl/workers/megatron_workers.py`: `input_tokenizer` may be `None`
- `verl/workers/rollout/sglang_rollout/sglang_rollout.py`: `val_kwargs.max_tokens` respected
- Line endings only (CRLF to LF, no other change): `verl/models/transformers/npu_patch.py`,
  `verl/tools/search_tool.py`, `verl/tools/utils/mcp_clients/McpClientManager.py`,
  `verl/tools/utils/search_r1_like_utils.py`, `verl/utils/reward_score/search_r1_like_qa_em.py`

Added:

- `verl/AGENTS.md`
- `verl/utils/reward_score/ttrl_math/__init__.py`, `grader.py`, `math_normalize.py`, `math_utils.py`
  (math answer grading; the files keep their original PRIME / NVIDIA copyright headers)

## Changes made in OPSE

Each file carries the additional notice
`Modified by the OPSE authors, 2026; see third_party/verl_generator/MODIFICATIONS.md.`
(or `Added by ...`). All of these features are off by default and are not used by the OPSE recipe; the
generator RL runs the stock GRPO path with the reward worker from `opse/generator`.

- `verl/trainer/ppo/ray_trainer.py`: opt-in token ledger (`+trainer.log_token_counts`, `+trainer.token_budget`)
  saved with and restored from checkpoints; metrics for the `tropd` / `fkl` distillation strategies and for
  Speculative-KD rollouts.
- `verl/workers/actor/dp_actor.py`: the top-k log-prob gather is chunked and gradient-checkpointed (numerically the
  same, avoids materialising the full fp32 log-softmax); the `tropd` and `fkl` distillation rewards; fixes for two
  `UnboundLocalError`s (`use_kl_loss` on the top-k path, `entropy_coeff != 0` on the 2-D path).
- `verl/workers/config/rollout.py`: config fields `teacher_top_k`, `skd_teacher_path`, `skd_top_k`,
  `skd_teacher_temperature`, `skd_gen_batch`.
- `verl/workers/fsdp_workers.py`: Speculative-KD rollout path (only when `skd_teacher_path` is set); fp32 teacher
  normaliser for `tropd` / `fkl`; the teacher's sampled-token log prob for `tropd`.
- Added `verl/workers/rollout/skd_rollout.py`: Speculative-KD rollouts with HF models instead of vLLM.

When vendoring, the only other edits were comments: the notices above and the removal of internal research notes
from two comments (`skd_rollout.py`, `fsdp_workers.py`). No code was deleted.
