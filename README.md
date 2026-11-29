<a name="readme-top"></a>

<h3 align="center">Zero-Data On-policy Self-Evolution of Large Language Models</h3>

<p align="center">
    📄 <a href="https://arxiv.org/abs/XXXX.XXXXX"><b>Paper</b></a>
    &nbsp;|&nbsp;
    📝 <a href="https://patrick-xu-py.github.io/xueqiang_patrick_xu/blog/opse/"><b>Blog</b></a>
    &nbsp;|&nbsp;
    💻 <a href="https://github.com/<org>/OPSE"><b>GitHub</b></a>
    &nbsp;|&nbsp;
    🤗 <a href="https://huggingface.co/<hf-org>"><b>Models &amp; Data</b></a>
</p>

---

## Introduction

On-policy self-distillation (OPSD) trains a model on its own rollouts against a frozen copy of itself that sees
privileged information, such as a reference solution. Without curated problems, reference solutions or a stronger
teacher, where can a model find this guidance, and how can it judge when to trust it? **On-Policy Self-Evolution
(OPSE)** is a zero-data method in which the model writes both the training problems and the privileged information
for its own OPSD. A **synthesizer** initialized from the model is trained with GRPO to write a problem together with
a hint for the teacher alone, which conveys a solution strategy without revealing the final answer. Its reward needs
no labels. The model then distills on the
problem–hint pairs whose hint changes its predictions least early in a response. No human-written problem, reference
answer or stronger model is used anywhere; an embedding model is used only to deduplicate the problems and keep them
diverse, never to judge correctness.

<p align="center">
    <img src="assets/overview.png" width="800"/>
</p>

The synthesizer's reward decides when the model can trust a hint it wrote for itself:

- **Consensus preserved.** The frozen model answers the problem k times without the hint (student) and k times with
  it (teacher). The hint counts only if the teacher's majority answer is the student's majority answer.
- **Consensus strengthened.** At least two student answers must agree, and the teacher must be more consistent than
  the student (s_T > s_S): the hint makes the model more certain of the answer it already prefers.
- **Divergence.** A trusted hint is rewarded by how much it changes the model's next-token distributions on its own
  responses (teacher vs. student, top-16 KL), so hints that change nothing earn nothing. Diversity and novelty
  penalties keep the synthesizer from repeating itself.

```
synthesizer RL (GRPO) ──> harvest ──> gates + dedup + filters ──> bank ──> select the lowest early divergence ──> OPSD ──> eval
```

One round improves Qwen3-4B-Instruct-2507 from 55.7 to 59.0 average accuracy on AMC23, AIME24, AIME25 and HMMT25, and
three rounds reach 62.6 ([Performance](#performance)). This repository contains one round of the method for
Qwen3-4B-Instruct-2507, with OPSD (the paper's) and two optional distillation losses, EAD and OPSD + EOPD.

> <div align="center">
> <b>
> 🚨 One model plays every role: synthesizer, student and teacher all start from Qwen3-4B-Instruct-2507, and the teacher is the frozen initial model with the hint in its prompt.
> </b>
> </div>

<details>
<summary><b>The reward, the selection and the distillation in detail</b></summary>

- **Synthesizer reward** (paper §3.2). For a generated pair (x, c), v(x, c) = 1 when the output is finished, parses as
  one `<problem>` and one `<hint>` block, and passes the problem and hint gates (length, no proof or multi-part
  problems, no answer in the hint). The frozen model samples k = 10 answers per side; s and â are the share and the
  answer of each side's largest answer cluster. With the finish gate g_fin (at most 20% truncated samples per side),
  the preservation gate g_same = 1[â_T = â_S] and the strengthening gate g_cons = 1[c_S(â_S) ≥ 2] · 1[s_T > s_S]
  (at least two student answers agree),

  R(x, c) = v · g_fin · g_cons · g_same · D(x, c) · max(0, 1 − λ · share(x)) · (1 − nov(x)),

  where D(x, c) is the hint-induced divergence of the frozen model on its own student rollouts, share(x) the fraction
  of x's group (8 generations) that falls in x's cluster (embedding distance 0.1, λ = 1) and nov(x) the fraction of
  the rank's last 256 problems with cosine similarity ≥ 0.9. GRPO runs 30 steps with 8 prompts × 8 samples per step.
- **Bank.** The step-30 synthesizer samples 48,000 outputs; the reward's gates, embedding and Jaccard deduplication
  and Ask-to-Distill's simple filters leave a bank of about 8,000 pairs.
- **Selection** (paper §3.4). Each pair is scored by D_L, the mean teacher–student KL over the first L = 512 tokens of
  4 student samples, and the N ≈ 1,600 pairs with the smallest D_L are the training set.
- **Distillation** (paper §3.5). The student sees only the problem and samples 8 responses; the frozen initial model
  sees the problem and the hint and scores every token. The loss is OPSD's clipped forward KL on the teacher's top-100
  tokens plus a tail bucket (per-term clip 0.05), 200 optimizer steps, learning rate 10⁻⁶.
- **Checkpoint.** Every 10th step is evaluated, and the step with the highest AMC23 accuracy is reported (AMC23 is
  the validation set; there is no held-out set of synthetic problems).

docs/PIPELINE.md documents every setting of every stage.

</details>

## Requirements

* Linux with NVIDIA GPUs of 80 GB (developed on 8 × A100-80GB), CUDA 12.8 drivers, and conda.
* Python `3.12`, PyTorch `2.8.0` (cu128), vLLM `0.11.0`, Ray `2.57.0`, flash-attn `2.8.1`, and two vendored veRL
  copies: `third_party/verl_generator` (veRL 0.7.0.dev0) for synthesizer RL and `third_party/verl_distill` (the
  E2-OPSD fork of veRL 0.8.0.dev0) for selection, distillation and evaluation. They need different `transformers`
  versions (4.56.2 / 4.57.3), hence two environments, both pinned in `requirements/` and installed by two scripts.
* Compute: one node with 8 GPUs runs every stage. Synthesizer RL puts the synthesizer on 4 GPUs and the frozen
  reward model on the other 4; distillation uses all 8; evaluation runs one cell per GPU. Stages 1–4 take about 28 h.
* Disk: a full run writes about 500 GB (checkpoints).

> <div align="center">
> <b>
> 🚨 The paper's evaluation (3 seeds × 16 samples, up to 38,912 tokens) runs AMC23 on 20 checkpoints per run and the three test sets on the selected one, plus the base model once: about 320 GPU-h, ~2 days of an 8-GPU node.
> </b>
> </div>

## Installation

```bash
git clone https://github.com/<org>/OPSE.git
cd OPSE

# first, where conda is, where the two environments go and how to activate them, and where models, data,
# checkpoints and outputs live (defaults: the active conda, else ~/anaconda3; directories inside the repository)
cp env.local.sh.example env.local.sh && $EDITOR env.local.sh

bash scripts/setup/setup_gen_env.sh        # conda env "opse_gen": synthesizer RL, harvest, bank (EXACT=1 pins every package)
bash scripts/setup/setup_distill_env.sh    # venv "opse_distill", an overlay on it: selection, distillation, evaluation

eval "$(bash -c 'source env.sh && echo "$DISTILL_ACTIVATE"')"
pip install -e .                           # the opse command (editable, no dependencies)
```

Without `pip install -e .`, `python -m opse` from the repository root is the same command. Every stage script sources
`env.sh` and activates the environment it needs, and `opse` runs its Python tools (`table`, `data`, `contamination`)
after `env.sh` in the distillation environment, so `opse` itself only needs Python 3. docs/INSTALL.md lists every
path variable, the exact package sets of the original runs and the disk use.

## Quick Start

Each stage is one `opse` command (`opse --help` lists them, `opse <command> --help` its flags), which runs the
stage's script under `scripts/`. `--dry-run` prints the resolved settings and the exact commands without running
anything. Every stage resumes where it stopped when rerun, and skips itself once its product exists.

### 1. Download the models and the evaluation data

```bash
opse models         # Qwen3-4B-Instruct-2507 and Qwen3-Embedding-4B at pinned revisions -> $MODEL_DIR
opse data           # AMC23, AIME24, AIME25, HMMT25 from their sources -> $DATA_DIR/verl, hash-checked
```

The repository ships no data. data/README.md lists the sources, revisions and licenses of the four benchmarks.

### 2. Run the whole recipe

```bash
opse run --dry-run              # plan every stage, run nothing
opse run                        # stages 1-4 on one 8-GPU node (~28 h) -> $OUT_DIR/syn_opsd_hN/hf/step-{10,..,200}
opse run --eval local           # ... then evaluate: base model, AMC23 on steps 10..200, test sets on the best step
opse run --method ead           # the same with EAD (or eopd: OPSD + EOPD) as the distillation loss
```

### 3. Or stage by stage

```bash
opse synth                      # 1. synthesizer RL: GRPO, 30 steps (4 + 4 GPUs)
opse harvest                    # 2a. 8 shards x 6,000 samples of the step-30 synthesizer
opse bank                       # 2b. gates, deduplication, filters -> the bank (~8,000 pairs)
opse select                     # 3. early divergence on 512-token prefixes -> the 1,600 lowest
opse distill                    # 4. OPSD, 200 steps on 8 GPUs (--method ead | eopd for the variants)
opse eval base                  # 5. the base model, once
opse eval syn_opsd_hN           #    AMC23 on steps 10, 20, .., 200, then the test sets on the best one
opse table syn_opsd_hN          #    every step against the base model, and the selected checkpoint
```

docs/PIPELINE.md describes every stage, its settings, products, resume rules and cost.

## Released Models and Data

| Name | What | Link |
|---|---|---|
| `OPSE-Qwen3-4B-Instruct-2507` | the OPSE student of Qwen3-4B-Instruct-2507: one round, OPSD (the paper's main result) | 🤗 `<hf-org>/OPSE-Qwen3-4B-Instruct-2507` (to be added) |
| `OPSE-Qwen3-4B-Instruct-2507-data` | the 1,600 selected (problem, hint) pairs it was distilled on | 🤗 `<hf-org>/OPSE-Qwen3-4B-Instruct-2507-data` (to be added) |

The student has the architecture, tokenizer and chat template of Qwen3-4B-Instruct-2507 and loads like it. Prompt it
with one user message, `"{problem}\n\nPlease reason step by step, and put your final answer within \boxed{}."`, in
non-thinking mode, and sample with temperature 0.6, top_p 0.95, top_k 20 and up to 38,912 new tokens.

## Evaluation

```bash
opse data                                                     # once: the four benchmarks
opse eval base                                                # once: the base model, the reference of the paired differences
opse eval --model <HF model dir> released                     # any Hugging Face model dir, e.g. the released student
opse eval syn_opsd_hN                                         # a run of your own: AMC23 on every 10th step, test sets on the best
opse table released syn_opsd_hN                               # the table, and the selected step of each run
```

The protocol is the paper's. AMC23 (83 problems) is the validation set; AIME24, AIME25 and HMMT25 (30 problems each)
are the test sets. Each benchmark is run with 3 seeds (17, 42, 1234) × 16 samples per problem, at temperature 0.6,
top_p 0.95 and top_k 20, with up to 38,912 new tokens and non-thinking prompts. For a run, `opse eval` first evaluates
every 10th checkpoint (`10 20 .. 200`) on AMC23 only, then the three test sets on the checkpoint with the highest AMC23
score (an exact tie goes to the earlier step), the paper's checkpoint rule; `opse table` prints the AMC23 curve, the
selected checkpoint in full and `selected <run>:<step>`. The base model and a model given with `--model` get all four benchmarks. A score is mean@16
accuracy in %, reported as the mean and standard deviation over the three seeds; Avg is the unweighted mean of the
four benchmarks, AMC23 included. `--scope all` evaluates all four benchmarks on every step instead (~60 GPU-h per
step), as the paper did for its training curves; the selected checkpoint and its numbers are the same either way.

Results land in `$OUT_DIR/<run>/eval/step-N/`; every finished cell is checked against the seed manifest of the
reference protocol (`opse/eval/seed_manifest.json`), and a killed evaluation resumes where it stopped. Several
`opse eval` processes, on one or several machines sharing `OUT_DIR`, split the cells between them.
docs/EVALUATION.md gives the details, how to sample the released model with transformers or vLLM, and the
contamination check.

## Performance

All numbers are from the paper: mean@16 accuracy (%) over three seeds, standard deviation in parentheses, at the
checkpoint with the highest AMC23 accuracy. Zero-Data marks methods that use no external data in post-training.

### Main results (one round)

| Model | Method | Zero-Data | AMC23 | AIME24 | AIME25 | HMMT25 | Avg. |
|---|---|:---:|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | Base | ✓ | 85.6 (0.5) | 61.4 (0.5) | 47.1 (1.7) | 28.9 (0.2) | 55.7 (0.4) |
| | OPSD | ✗ | 84.8 (0.1) | 62.4 (1.4) | 45.6 (1.5) | 29.5 (0.8) | 55.6 (0.5) |
| | GRPO | ✗ | 84.4 (0.8) | 61.7 (0.5) | 45.6 (1.8) | 29.1 (1.7) | 55.2 (0.6) |
| | R-Zero | ✓ | 84.7 (0.3) | 61.2 (1.1) | 46.3 (1.0) | 29.1 (0.4) | 55.3 (0.6) |
| | G-Zero | ✓ | 85.1 (0.7) | 62.6 (1.1) | 47.1 (0.2) | 29.2 (0.2) | 56.0 (0.3) |
| | **OPSE** | ✓ | **88.3** (0.8) | **64.8** (1.2) | **51.2** (0.8) | **31.6** (0.4) | **59.0** (0.2) |
| OLMo-3-7B-Instruct | Base | ✓ | 80.5 (0.3) | 52.8 (1.2) | 37.8 (0.2) | 23.3 (0.4) | 48.6 (0.4) |
| | OPSD | ✗ | 80.5 (0.4) | 52.8 (1.3) | 38.3 (1.8) | 22.4 (0.5) | 48.5 (0.7) |
| | GRPO | ✗ | 80.9 (1.1) | 52.6 (0.4) | 38.6 (0.8) | 23.5 (0.5) | 48.9 (0.2) |
| | R-Zero | ✓ | 80.3 (0.8) | 51.5 (0.6) | 37.5 (0.9) | 22.3 (0.9) | 47.9 (0.7) |
| | G-Zero | ✓ | 80.3 (1.2) | 52.9 (1.2) | 39.2 (0.6) | **24.7** (0.7) | 49.3 (0.7) |
| | **OPSE** | ✓ | **82.1** (0.3) | **53.1** (0.9) | **40.9** (0.6) | 24.2 (0.9) | **50.1** (0.2) |
| Ministral-3-8B-Instruct-2512 | Base | ✓ | 71.9 (0.5) | 37.8 (0.6) | 28.1 (0.6) | 17.2 (0.4) | 38.7 (0.1) |
| | OPSD | ✗ | 62.2 (0.6) | 33.3 (0.8) | 27.4 (1.6) | 13.8 (0.4) | 34.2 (0.4) |
| | GRPO | ✗ | **72.0** (1.1) | 38.3 (1.3) | 27.8 (0.8) | 16.7 (0.9) | 38.7 (0.6) |
| | R-Zero | ✓ | 70.7 (0.3) | 37.2 (0.5) | 26.9 (0.3) | 15.7 (0.5) | 37.6 (0.2) |
| | G-Zero | ✓ | 70.8 (0.3) | 39.9 (0.3) | 29.2 (1.5) | 17.4 (0.3) | 39.3 (0.4) |
| | **OPSE** | ✓ | 71.4 (0.3) | **42.6** (0.3) | **31.3** (1.3) | **18.2** (0.8) | **40.9** (0.4) |

OPSD and GRPO train on curated DeepMath problems; R-Zero and G-Zero are zero-data self-evolution baselines. This
repository contains the OPSE recipe for Qwen3-4B-Instruct-2507.

### Distillation losses (Qwen3-4B-Instruct-2507)

The same synthesized and selected pairs, distilled with each loss (`opse distill --method opsd | eopd | ead`):

| Method | AMC23 | AIME24 | AIME25 | HMMT25 | Avg. |
|---|---|---|---|---|---|
| Base | 85.6 (0.5) | 61.4 (0.5) | 47.1 (1.7) | 28.9 (0.2) | 55.7 (0.4) |
| OPSD (default) | 88.3 (0.8) | **64.8** (1.2) | 51.2 (0.8) | 31.6 (0.4) | 59.0 (0.2) |
| OPSD + EOPD | 85.5 (0.4) | 62.9 (0.8) | 47.4 (1.9) | 29.0 (0.3) | 56.2 (0.4) |
| EAD | **89.2** (0.2) | **64.8** (1.2) | **56.0** (1.1) | **32.8** (0.5) | **60.7** (0.4) |

### Iterative training (Qwen3-4B-Instruct-2507)

Each round restarts the method from the previous round's selected checkpoint (not included in this repository; see
docs/DEVIATIONS.md):

| Round | AMC23 | AIME24 | AIME25 | HMMT25 | Avg. |
|---|---|---|---|---|---|
| Base | 85.6 (0.5) | 61.4 (0.5) | 47.1 (1.7) | 28.9 (0.2) | 55.7 (0.4) |
| 1 | 88.3 (0.8) | 64.8 (1.2) | 51.2 (0.8) | 31.6 (0.4) | 59.0 (0.2) |
| 2 | 89.5 (0.3) | 66.0 (1.8) | 56.2 (0.5) | 33.6 (0.5) | 61.3 (0.5) |
| 3 | **90.0** (0.2) | **66.6** (0.4) | **59.0** (0.8) | **34.9** (1.1) | **62.6** (0.4) |

<p align="center">
    <img src="assets/iterative_training.png" width="760"/>
</p>

## Repository Layout

| Path | Contents |
|---|---|
| `opse/` | the package: `generator` (synthesizer RL and its reward worker), `bank` (harvest, deduplication, filters), `select` (early-divergence selection), `distill` (OPSD, EAD and OPSD + EOPD losses, teacher inputs, veRL entry point), `eval` (results table, seed manifest), shared `common` code; the `opse` command (`cli.py`) |
| `scripts/` | one script per stage (`run_pipeline.sh`, `stage1_generator_rl.sh` .. `stage5_eval.sh`), checkpoint conversion, environment setup and downloads, the contamination check |
| `configs/` | synthesizer RL settings (`generator_rl.env`), distillation settings shared by the losses and one file per loss (`distill_methods/`), evaluation, pinned model revisions |
| `third_party/` | the two vendored, modified veRL copies (each with MODIFICATIONS.md) |
| `data/` | README.md only: where the downloaded benchmarks and the pipeline's datasets go, with sources and licenses |
| `tests/` | CPU tests, compared with the original code and data where available |
| `docs/` | the documentation below |
| `requirements/`, `env.sh` | the two environments (with the exact package sets of the original runs); paths and environment activation |

Documentation:

- [docs/INSTALL.md](docs/INSTALL.md): environments, models, evaluation data, path variables, disk.
- [docs/PIPELINE.md](docs/PIPELINE.md): every stage, its command, settings, products, resume rules and cost.
- [docs/EVALUATION.md](docs/EVALUATION.md): the evaluation protocol, the results table, evaluating a released model, the contamination check.
- [docs/DEVIATIONS.md](docs/DEVIATIONS.md): implementation details a reader of the paper might not expect, what is not included, known behaviours.
- [docs/LAYOUT.md](docs/LAYOUT.md): the repository layout, file by file.
- [docs/TESTS.md](docs/TESTS.md): the tests and what they establish.
- [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md): common errors and their fixes.

## Acknowledgements

Our distillation code is built on [E2-OPSD](https://github.com/orionfei/E2-OPSD) and its fork of
[veRL](https://github.com/volcengine/verl): the OPSD, EAD and OPSD + EOPD losses, the teacher inputs and the
evaluation protocol come from there. The synthesizer RL runs on the veRL copy distributed with
[OPD](https://github.com/thunlp/OPD), and the bank uses the question filters of Ask-to-Distill. We thank the authors
for releasing their code. Our changes are listed in NOTICE and in each `third_party/*/MODIFICATIONS.md`. We also thank
the maintainers of [vLLM](https://github.com/vllm-project/vllm) and the providers of the evaluation benchmarks
(data/README.md).

## How to cite

If you extend or use this work, please cite the paper where it was introduced:

```
@misc{sun2026opse,
      title={Zero-Data On-policy Self-Evolution of Large Language Models},
      author={Jiashuo Sun and Xueqiang Xu and Hao Zhang and Chengsong Huang and Shaokun Zhang and Yixuan Xie and Heng Wang and Pengcheng Jiang and Tao Feng and Jiaxuan You and Jiaxin Huang and Shaowen Wang and Jiawei Han},
      year={2026},
      note={arXiv identifier to be added},
}
```

## License

The code in this repository is released under the MIT License (LICENSE). Vendored and adapted third-party code keeps
its own license (NOTICE, `licenses/`, `third_party/*/LICENSE`). The downloaded benchmarks keep their sources' licenses
(data/README.md); HMMT February 2025 is CC BY-NC-SA 4.0 (non-commercial).

<p align="right" style="font-size: 14px; color: #555; margin-top: 20px;">
    <a href="#readme-top" style="text-decoration: none; color: #007bff; font-weight: bold;">
        ↑ Back to Top ↑
    </a>
</p>
