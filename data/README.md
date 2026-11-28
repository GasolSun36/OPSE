# data/

`DATA_DIR` in `env.sh` points here by default. The repository ships no data, no benchmark questions and no answers:
this README is the only file here. Two kinds of files land in `DATA_DIR`:

- the four evaluation benchmarks, downloaded from their sources (links below) by
  `python scripts/setup/download_eval_data.py`;
- every dataset of the recipe, written by the pipeline at run time (no training data is downloaded or shipped).

Everything under `data/` except this README is ignored by git. Write analysis outputs that quote benchmark text, such
as those of `scripts/contamination_check.py`, outside the checkout (e.g. `--out /path/outside/the/checkout/contamination`;
the default `OUT_DIR`, `<repository>/outputs`, is inside it).

## Evaluation benchmarks (downloaded)

```bash
python scripts/setup/download_eval_data.py            # download, convert, verify -> $DATA_DIR/verl (or --out DIR)
python scripts/setup/download_eval_data.py --verify   # verify the files already there, without network access
```

The script needs `huggingface_hub`, `pandas` and `pyarrow` (either environment of the repository has them). It honours
`HF_ENDPOINT`, `HF_HOME` / `HF_HUB_CACHE` and `HF_TOKEN`; for a machine without network access, download the two source
files elsewhere and pass them with `--rlcsd-file` / `--hmmt-file`. It writes to a temp dir and moves the files into
place only once all five verify; a run that finds them already verified does nothing (`--force` rebuilds).

| Path | Read by | What it is |
|---|---|---|
| `verl/{amc23,aime24,aime25,hmmt25}/val.parquet` | stage 5 (38k eval) | per-benchmark eval sets (83 / 30 / 30 / 30 problems). The seed manifest hashes these exact rows, so do not evaluate on the combined file |
| `verl/amc23+aime24+aime25+hmmt25/val.parquet` | stage 4 config, stage 5 | the four benchmarks concatenated in this order (173 problems). Stage 4: only so that the config's `val_dataset` resolves; no validation runs during training. Stage 5: an eval cell hands it to veRL as the (unused) train file, which must hold one full train batch of 32 rows (the 30-row AIME / HMMT files do not), so evaluation needs no training data |

Sources (Hugging Face datasets, at pinned revisions):

| Benchmarks | Source | How the files are made |
|---|---|---|
| AMC23, AIME24, AIME25 | [Leyiii/RLCSD](https://huggingface.co/datasets/Leyiii/RLCSD/tree/33d7de919af5b03257ff92c30303fddf9afdda4a), file `amc23+aime24+aime25/val.parquet` (revision `33d7de919af5b03257ff92c30303fddf9afdda4a`, 143 rows), compiled from [AI-MO/aimo-validation-amc](https://huggingface.co/datasets/AI-MO/aimo-validation-amc) (AMC23: 83 AMC 12 problems from 2022 and 2023 with integer answers; its 2023 part is the 40-problem math-ai/amc23), [math-ai/aime24](https://huggingface.co/datasets/math-ai/aime24) (AIME24) and [opencompass/AIME2025](https://huggingface.co/datasets/opencompass/AIME2025) (AIME25) | already in the veRL format; split by `data_source`, row order kept |
| HMMT25 | [MathArena/hmmt_feb_2025](https://huggingface.co/datasets/MathArena/hmmt_feb_2025/tree/6fdc4277120810ff75aa22d2d5489b91f7a262a1), file `data/train-00000-of-00001.parquet` (revision `6fdc4277120810ff75aa22d2d5489b91f7a262a1`, 30 rows) | converted to the veRL format without changing questions or answers: row i -> prompt `[{"role": "user", "content": problem}]`, `reward_model` `{"ground_truth": answer, "style": "rule-lighteval/MATH_v2"}`, `data_source` `hmmt25`, `ability` `MATH`, `extra_info` `{"index": i, "problem": problem}` |

Every row has the five columns `prompt`, `reward_model`, `data_source`, `ability`, `extra_info`. The student prompt
of the evaluation is built from `extra_info.problem` (`opse.common.prompts`).

### Checks

The bytes of a parquet file depend on the pandas / pyarrow versions; its rows do not. The script therefore checks, per
file, the row count and the sha256 of its rows as canonical JSON (pyarrow `Table.to_pylist()` over the five columns,
`json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))`, UTF-8):

| File | Rows | Content sha256 |
|---|---|---|
| `verl/amc23/val.parquet` | 83 | `44febb3363155cb6c20a8fdabfd7c7ff5089f2bb23da6f5bb9dc43fda0a300b9` |
| `verl/aime24/val.parquet` | 30 | `6ea3ee676b0a21a2c8c48017c884f6719dba56f9c5f1bacbf7e89e8b8b1c72b1` |
| `verl/aime25/val.parquet` | 30 | `7b11374d174708898e4dda87eb6668dc9204a050ebb3088e177041d180670232` |
| `verl/hmmt25/val.parquet` | 30 | `d57a3f3cac6f44a921fa8beb73b7f75697e0212d41e2379640ec3fccb7e10a0f` |
| `verl/amc23+aime24+aime25+hmmt25/val.parquet` | 173 | `24862a567a25dea9f76d849e93cc26e5c680379c4114543c1eed65b017e2114a` |

It also recomputes, per benchmark, the `seed_manifest_hash` that an eval cell records (the protocol plus the hashes of
the ordered prompts and answers; `opse.eval.manifest.benchmark_seed_manifest_hash`) and compares it with the
reference seed manifest `opse/eval/seed_manifest.json`, the hashes every eval cell is checked against. These are
the files the reference run was evaluated on.

### Licenses

The benchmarks are not redistributed by this repository; they are downloaded from their sources and keep their own
licenses:

- RLCSD data: MIT. AMC23 and AIME24 as compiled by AI-MO and math-ai: Apache License 2.0. AIME25 as compiled by
  OpenCompass: MIT.
- HMMT February 2025 (Harvard-MIT Mathematics Tournament, distributed by [MathArena](https://matharena.ai/)):
  CC BY-NC-SA 4.0 (non-commercial, share-alike). Neither MathArena nor HMMT endorses this project.

## Written by the pipeline

`scripts/run_pipeline.sh` (or the stage scripts) writes these into `DATA_DIR`, under the default names (a run with
`TAG=<t>` appends `_<t>`). A stage is skipped when its product is already there, so a dataset placed here under
these names is used as is.

| Path | Written by | What it is |
|---|---|---|
| `prompts/GENRL_HINT_NOANS.parquet` | stage 1 (`python -m opse.generator.build_prompts`), when missing | the generator's train file: 4096 identical rows of its fixed prompt (system `qh_format.SYS_HINT_NOANS`: write `<problem>...</problem><hint>...</hint>`, and the hint must NOT reveal the final answer; user `qh_format.USER_HINT`) |
| `banks/hN30_i4.raw.jsonl` | stage 2b (`opse.bank.build_bank`) | 8 x 6000 harvested samples of the step-30 generator that pass the reward's gates, after embedding dedup (cos >= 0.95) and Jaccard dedup |
| `banks/hN30_i4.jsonl` (+ `.simple_filter.json`) | stage 2b (`opse.bank.simple_filter`) | the bank after Ask-to-Distill's simple question / hint filters (the reason for each removal is in the `.json`) |
| `verl/syn_hN_i4/train.parquet` | stage 2b (`opse.bank.build_parquet`) | the bank as a veRL parquet (`data_source` = `syn_hN_i4`; problem in the prompt, hint in `extra_info.solution`) |
| `verl/syn_hN/train.parquet`, `rows.txt` | stage 3 (`opse.select.pick`) | **the training set** of stage 4 (every method): the 1600 rows of `syn_hN_i4` with the smallest teacher-student KL, in bank order; `rows.txt` = their row ids in `syn_hN_i4` |

Other products go elsewhere:
- `$OUT_DIR/filt/score_kl_hN/shard{0..47}.jsonl`: the stage-3 KL scores, one line per row (KL on 4 student samples,
  each generated for only 512 tokens: `"kl_tokens": 512`).
- `$OUT_DIR/<run>/`: stage-4 checkpoints and evaluations (stages 4-5; `<run>` = `syn_opsd_hN`, `syn_ead_hN` or
  `syn_eopd_hN` for `DISTILL_METHOD` opsd / ead / eopd).
- `$OUT_DIR/base/eval/`: the base model's evaluation (`bash scripts/stage5_eval.sh base`), the reference of the
  paired differences in the results table.
- `$GEN_OUT/<exp>/`: the generator's reward dumps and the harvest shards (stages 1-2a).
- `$CKPT_DIR/<exp>/`: the generator checkpoints (stage 1).

Everything under `data/` except this README is ignored by git (`.gitignore`).
