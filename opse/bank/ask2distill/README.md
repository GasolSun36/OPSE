# Vendored Ask-to-Distill filters

The five pure-Python files of Ask-to-Distill that `opse.bank.simple_filter` needs (`comp_filter`,
`strong_filter` and their helpers `jaccard`, `norm_text`), under the Apache License 2.0
(`licenses/Ask-to-Distill-Apache-2.0.txt`):

    __init__.py  common/__init__.py  common/text.py  filter/__init__.py  filter/math_filter.py

Upstream: the `ask2distill` package (`ask2distill/__init__.py`, `ask2distill/common/`, `ask2distill/filter/math_filter.py`)
of the code release for *Ask to Distill: Learning to Synthesize Data for On-Policy Distillation* (2026, preprint).
That release is Apache-2.0 (`license = { text = "Apache-2.0" }` in its `pyproject.toml`). Its `LICENSE` is the unfilled Apache-2.0 text with no named copyright holder, so the copyright
belongs to the Ask-to-Distill authors. The release had no public URL when these files were vendored.

Changes from upstream (each file carries a notice):

- a license header comment at the top of every file;
- `filter/math_filter.py`: `from ask2distill.common.text import jaccard, norm_text` became the relative import
  `from ..common.text import jaccard, norm_text`, so the package works as `opse.bank.ask2distill` without a
  `sys.path` entry.

The code is otherwise byte-identical to upstream; `tests/test_bank_simple_filter.py` checks that the filter reproduces
the reference run's filtered bank `banks/hN30_i4.jsonl` byte for byte (with `OPSE_REF_DATA` set; see docs/TESTS.md).
