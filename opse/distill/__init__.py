"""Stage 4: on-policy self-distillation (veRL, distillation fork third_party/verl_distill), three methods
(DISTILL_METHOD of scripts/stage4_distill.sh): opsd (OPSD, the default), ead (EAD), eopd (OPSD + EOPD).

train      entry point ``python -m opse.distill.train`` (all three methods) and the veRL hooks (student prompt,
           teacher inputs)
teacher    teacher prompts and teacher input packing (pure functions)
opsd_loss  the OPSD loss math (top-k + tail support, clipped KL / generalised JSD), called by the fork's policy loss
           ``opsd``; its support, clip and token mean are shared with EAD
ead_loss   the EAD loss math (BER routing + AGD weighting), called by the fork's policy loss ``e2opsd``
eopd_loss  the OPSD + EOPD loss math (clipped sampled reverse KL + entropy-gated top-k forward KL), called by the
           fork's policy loss ``eopd``
reward     boxed-answer reward / accuracy (veRL custom reward function; also used by the evaluation)
"""
