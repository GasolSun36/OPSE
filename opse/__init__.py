"""OPSE: self-generated problems + on-policy self-distillation for a single model.

Subpackages:
  opse.common     prompts, answer extraction/equivalence, <problem>/<hint> format and gates, embeddings, text utils
  opse.generator  generator RL: the reward worker plugged into veRL's GRPO trainer (third_party/verl_generator)
  opse.bank       harvest from the trained generator, dedup into a bank, simple filters, veRL parquet
  opse.select     the selection filter: teacher-student KL on 4 student samples, each generated for only K = 512
                       tokens by default (0 = full responses), pick the smallest-KL rows
  opse.distill    on-policy self-distillation: OPSD (default), EAD or OPSD + EOPD (E2-OPSD's losses, the frozen
                       initial model as teacher; third_party/verl_distill)
  opse.eval       38k paper-protocol evaluation helpers and the results table
"""
__version__ = "0.1.0"
