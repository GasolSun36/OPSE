# Added by the OPSE authors, 2026; see third_party/verl_generator/MODIFICATIONS.md.
"""Speculative-KD rollouts without vLLM (a research baseline; not used by the OPSE recipe).

SKD (Xu et al., google-research/speculative_kd) changes only how the training sequence is
sampled: the student samples each token; if it is not in the teacher's top-K at that
position, it is replaced by a sample from the teacher, and generation continues from the
corrected prefix. The loss is token-level KD on the resulting interleaved sequence.

The released code does this with batch-1 HF assisted decoding (gamma=5 student proposals,
cut at the first rejection), equivalent to the token-level rule here. Deliberate differences:
student at our rollout temperature (1.0; the released code proposes at the teacher's T=0.2,
top-p 0.5), acceptance on the raw teacher top-K (released: top-K of the top-p-warped teacher),
replacement sampled from the teacher's top-K renormalised.
We decode both models in lockstep, one token per step, each with its own KV cache, on a
bf16 copy of the current student (synced from the FSDP actor every step) and of the teacher.
Output has the exact layout of vllm_rollout_spmd.generate_sequences, plus a per-token
`skd_corrected` mask (1 = teacher replaced the student's token) for metrics.
"""

import torch
from tensordict import TensorDict
from transformers import AutoModelForCausalLM

from verl import DataProto
from verl.utils.torch_functional import get_response_mask


def _sample(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """one sample per row of fp32 logits (Gumbel-max == multinomial over softmax(logits / T))"""
    if temperature <= 0:
        return logits.argmax(-1)
    g = -torch.empty_like(logits).exponential_().log()
    return (logits / temperature + g).argmax(-1)


class SKDGenerator:
    def __init__(self, student_path, teacher_path, response_length, top_k=25, temperature=1.0,
                 teacher_temperature=1.0, gen_batch=16, attn_implementation="flash_attention_2"):
        kw = dict(torch_dtype=torch.bfloat16, attn_implementation=attn_implementation)
        # built on CPU; moved to the GPU only around generation (the actor update needs the memory)
        self.student = AutoModelForCausalLM.from_pretrained(student_path, **kw).eval()
        self.teacher = AutoModelForCausalLM.from_pretrained(teacher_path, **kw).eval()
        assert self.student.config.vocab_size == self.teacher.config.vocab_size, "SKD needs one token-id space"
        self.response_length = response_length
        self.top_k = top_k
        self.temperature = temperature
        self.teacher_temperature = teacher_temperature
        self.gen_batch = gen_batch

    @torch.no_grad()
    def load_student_weights(self, named_tensors):
        sd = self.student.state_dict()
        seen = set()
        for name, t in named_tensors:
            if name in sd:
                sd[name].copy_(t.to(device=sd[name].device, dtype=sd[name].dtype))
                seen.add(name)
        missing = [k for k in sd if k not in seen and not (k == "lm_head.weight" and self.student.config.tie_word_embeddings)]
        assert not missing, f"SKD student weight sync missed {len(missing)} tensors, e.g. {missing[:3]}"

    def to(self, device):
        self.student.to(device)
        self.teacher.to(device)
        return self

    @torch.inference_mode()
    def _decode_chunk(self, idx, attention_mask, position_ids, eos, pad_id):
        B = idx.size(0)
        dev = idx.device
        kw = dict(use_cache=True, logits_to_keep=1)
        s_out = self.student(input_ids=idx, attention_mask=attention_mask, position_ids=position_ids, **kw)
        t_out = self.teacher(input_ids=idx, attention_mask=attention_mask, position_ids=position_ids, **kw)
        s_kv, t_kv = s_out.past_key_values, t_out.past_key_values
        s_log, t_log = s_out.logits[:, -1].float(), t_out.logits[:, -1].float()
        del s_out, t_out
        am = attention_mask
        pos = position_ids[:, -1:]
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        toks, corr = [], []
        for _ in range(self.response_length):
            y_s = _sample(s_log, self.temperature)
            t_val, t_idx = t_log.topk(self.top_k, dim=-1)
            in_top = (t_idx == y_s.unsqueeze(-1)).any(-1)
            # the replacement is a teacher sample restricted to the same top-K (renormalised), so a
            # correction is always a token the acceptance rule itself would keep; in the released code
            # the replacement comes from the teacher's T=0.2/top-p 0.5 nucleus, which sits inside it
            y_t = t_idx.gather(-1, _sample(t_val, self.teacher_temperature).unsqueeze(-1)).squeeze(-1)
            y = torch.where(in_top, y_s, y_t)
            live = ~done
            y = torch.where(live, y, torch.full_like(y, pad_id))
            toks.append(y)
            corr.append(live & ~in_top)
            done = done | torch.isin(y, eos)
            if bool(done.all()):
                break
            # the new token is real for every row that was still live; rows finished before it are padding
            am = torch.cat([am, live.to(am.dtype).unsqueeze(-1)], dim=-1)
            pos = pos + 1
            s_out = self.student(input_ids=y.unsqueeze(-1), attention_mask=am, position_ids=pos,
                                 past_key_values=s_kv, **kw)
            t_out = self.teacher(input_ids=y.unsqueeze(-1), attention_mask=am, position_ids=pos,
                                 past_key_values=t_kv, **kw)
            s_kv, t_kv = s_out.past_key_values, t_out.past_key_values
            s_log, t_log = s_out.logits[:, -1].float(), t_out.logits[:, -1].float()
            del s_out, t_out
        resp = torch.stack(toks, dim=1)
        c = torch.stack(corr, dim=1).float()
        del s_kv, t_kv
        return resp, c

    def generate_sequences(self, prompts: DataProto) -> DataProto:
        idx = prompts.batch["input_ids"]  # (bs, prompt_length), left-padded
        attention_mask = prompts.batch["attention_mask"]
        position_ids = prompts.batch["position_ids"]
        eos_token_id = prompts.meta_info["eos_token_id"]
        pad_id = prompts.meta_info["pad_token_id"]
        eos = torch.tensor(eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id], device=idx.device)
        B, R = idx.size(0), self.response_length
        response = torch.full((B, R), pad_id, dtype=idx.dtype, device=idx.device)
        corrected = torch.zeros((B, R), dtype=torch.float32, device=idx.device)
        for s in range(0, B, self.gen_batch):
            e = min(B, s + self.gen_batch)
            r, c = self._decode_chunk(idx[s:e], attention_mask[s:e], position_ids[s:e], eos, pad_id)
            response[s:e, : r.size(1)] = r
            corrected[s:e, : c.size(1)] = c
            torch.cuda.empty_cache()

        # layout identical to vllm_rollout_spmd.generate_sequences
        seq = torch.cat([idx, response], dim=-1)
        delta_position_id = torch.arange(1, R + 1, device=position_ids.device).unsqueeze(0).expand(B, -1)
        position_ids = torch.cat([position_ids, position_ids[..., -1:] + delta_position_id], dim=-1)
        response_attention_mask = get_response_mask(response_id=response, eos_token=eos_token_id, dtype=attention_mask.dtype)
        attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)
        batch = TensorDict(
            {
                "prompts": idx,
                "responses": response,
                "input_ids": seq,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "skd_corrected": corrected * response_attention_mask.float(),
            },
            batch_size=B,
        )
        return DataProto(batch=batch, non_tensor_batch=prompts.non_tensor_batch)
