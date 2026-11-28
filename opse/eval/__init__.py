"""38k paper-protocol evaluation helpers (CPU only; the GPU cells run through scripts/lib/eval_cell.sh).

  opse.eval.compact   compact an eval dir into a small json; write the reference seed manifest
  opse.eval.manifest  check finished cells against the reference seed manifest (seed_manifest.json here)
  opse.eval.table     the paper-protocol table (mean@16 over 3 seeds, avg4, paired diff vs base)
"""
