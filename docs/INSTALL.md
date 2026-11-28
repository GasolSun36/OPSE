# Installation

Requirements: Linux, NVIDIA GPUs with 80 GB (the original run used 8 x A100-80GB per node), CUDA 12.8 drivers, conda.

**Two environments.** The two veRL versions need different `transformers` versions, so there are two environments.

```bash
# 1. generator env (conda; Python 3.12, torch 2.8.0+cu128, vllm 0.11.0, transformers 4.56.2, ray 2.57.0, flash-attn 2.8.1)
bash scripts/setup/setup_gen_env.sh                  # (opse setup-gen-env) EXACT=1 also pins every package of the original run
# 2. distillation env: a venv overlay on the generator env (transformers 4.57.3, math-verify, ...)
bash scripts/setup/setup_distill_env.sh              # (opse setup-distill-env)
```

`requirements/frozen/` lists the exact package sets of the original runs (`pip freeze` / `conda list`; there the
environments still carry their old names `self_opsd_gen` / `self_opsd_distill`).

**Models.** Both models are downloaded to `$MODEL_DIR`, at the revisions pinned in `configs/models.txt`. Every job runs
with `HF_HUB_OFFLINE=1`.

```bash
bash scripts/setup/download_models.sh                # Qwen3-4B-Instruct-2507 (~8 GB) and Qwen3-Embedding-4B (~8 GB)
```

**Evaluation data.** The repository ships no data. The four benchmarks (AMC23, AIME24, AIME25, HMMT25) are downloaded
from Hugging Face at pinned revisions and written in the veRL format to `$DATA_DIR/verl/` (five files, ~0.2 MB):

```bash
python scripts/setup/download_eval_data.py           # needs huggingface_hub, pandas, pyarrow (either env has them)
python scripts/setup/download_eval_data.py --verify  # check the files without network access
```

The script verifies every file (row counts, a content hash, and the per-benchmark hash of the evaluation's seed
manifest) and exits 1 on any mismatch. Stage 4 (its veRL `val_dataset`) and stage 5 need these files and stop with
exit 2 when they are missing. Sources, revisions, hashes and licenses are in `data/README.md`; the HMMT February 2025
problems are CC BY-NC-SA 4.0 (non-commercial).

**Paths.** `env.sh` defines every path. All of them default to directories inside the repository: `models/`,
`data/`, `outputs/`, `checkpoints/`, `gen_out/`, `logs/`, `runtime_cache/`. To override them for a machine, copy
`env.local.sh.example` to `env.local.sh` and edit it; `env.local.sh` is sourced first and is not tracked. A relative
path is taken relative to the repository root.

| Variable | Default | Holds |
|---|---|---|
| `MODEL_DIR` | `models/` | the two model snapshots (`BASE_MODEL`, `EMB_MODEL`) |
| `DATA_DIR` | `data/` | the eval benchmarks (`verl/{amc23,aime24,aime25,hmmt25,amc23+aime24+aime25+hmmt25}`, from `download_eval_data.py`) and the datasets the pipeline writes (`prompts/`, `banks/`, `verl/syn_*`) |
| `CKPT_DIR` | `checkpoints/` | generator RL checkpoints `<exp>/global_step_N`, merged `<exp>/eval_hf/stepN` |
| `GEN_OUT` | `gen_out/` | generator reward dumps, harvest shards `<exp>/harvest/` |
| `OUT_DIR` | `outputs/` | stage-4 runs `<run>/{ckpt,hf/step-N,eval/step-N}`, selection scores `filt/score_kl_<tag>` |
| `LOG_DIR` | `logs/` | all logs |
| `GEN_ACTIVATE`, `DISTILL_ACTIVATE` | conda env `opse_gen`, venv `~/venvs/opse_distill` | the commands that activate the two environments |

**The package itself** needs no installation: every script puts the repository root and the matching
`third_party/verl_*` copy on `PYTHONPATH`. `pip install -e .` (editable, no dependencies) adds the `opse` command;
without it, `python -m opse` from the repository root is the same command. A non-editable install is not supported
(the scripts and configs are read from the checkout), and the veRL copies must never be installed. The
`python -m opse.*` commands in these docs run in the distillation env (`source env.sh && eval "$DISTILL_ACTIVATE"`)
from the repository root.

**Disk.** A full run writes about 500 GB: 6 generator checkpoints of ~47 GB each (only `global_step_30` is needed
afterwards), 2 stage-4 FSDP checkpoints of ~23 GB, and 20 merged stage-4 checkpoints of ~8 GB.
