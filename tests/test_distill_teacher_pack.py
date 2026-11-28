"""CPU tests of the teacher-input packing (opse.distill.teacher.pack_teacher_inputs).

The actor reads the teacher's distribution for response token k at position ``last_valid - L + k`` of the packed
teacher row (``last_valid`` = the row's last attended position, ``L`` = the row's response_mask length; see
DataParallelPPOActor._response_predictor_positions in third_party/verl_distill). That is only correct if the packed
row ends with exactly the L valid response tokens. These tests check that property, in particular for a valid token
equal to the pad id (Qwen3's ``<|endoftext|>`` is both the pad token and a stop token), which the earlier pad-id
filter dropped, shifting the whole row by one position.

    python -m pytest -q tests/test_distill_teacher_pack.py
"""
import pytest

torch = pytest.importorskip("torch")

from opse.distill.teacher import pack_teacher_inputs   # noqa: E402

PAD = 151643  # Qwen3 <|endoftext|>: pad token and stop token
IM_END = 151645


def _rows(rows, width):
    """responses / response_mask tensors of the given valid prefixes, right-padded with PAD."""
    responses = torch.full((len(rows), width), PAD, dtype=torch.long)
    mask = torch.zeros((len(rows), width), dtype=torch.long)
    for i, r in enumerate(rows):
        responses[i, :len(r)] = torch.tensor(r, dtype=torch.long)
        mask[i, :len(r)] = 1
    return responses, mask


def _check_alignment(tensors, responses, mask):
    """Every valid response token sits where the actor's end-anchored alignment looks for it."""
    ids, att = tensors["teacher_input_ids"], tensors["teacher_attention_mask"]
    for i in range(ids.shape[0]):
        L = int(mask[i].sum())
        last_valid = int(torch.nonzero(att[i]).max())
        for k in range(L):
            predictor = last_valid - L + k
            assert att[i, predictor] == 1
            assert int(ids[i, predictor + 1]) == int(responses[i, k]), (i, k)


def test_pad_id_inside_valid_prefix_is_kept():
    rows = [[11, 12, 13, IM_END],          # stops on <|im_end|>
            [21, 22, PAD],                 # stops on <|endoftext|> (= pad id)
            [31, PAD, 33, 34, PAD],        # pad id in the middle and at the end
            []]                            # empty response
    responses, mask = _rows(rows, 6)
    prompts = [[1, 2, 3], [4, 5], [6], [7, 8, 9, 10]]
    tensors, stats = pack_teacher_inputs(prompts, responses, mask, total_budget=100, pad_id=PAD)
    ids, att, pos = tensors["teacher_input_ids"], tensors["teacher_attention_mask"], tensors["teacher_position_ids"]
    max_prompt = max(len(p) for p in prompts)
    assert ids.shape[1] == max_prompt + max(len(r) for r in rows)
    for i, (p, r) in enumerate(zip(prompts, rows)):
        valid = ids[i][att[i].bool()].tolist()
        assert valid == p + r, i
        assert pos[i][att[i].bool()].tolist() == list(range(len(p) + len(r)))
        assert ids[i, max_prompt:max_prompt + len(r)].tolist() == r  # every response starts at the same column
    assert stats["teacher_prompt_truncated"].tolist() == [0.0] * 4
    _check_alignment(tensors, responses, mask)


def test_budget_cuts_prompt_from_left_never_response():
    rows = [[21, 22, PAD], [31, 32, 33, 34, 35]]
    responses, mask = _rows(rows, 5)
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8]]
    tensors, stats = pack_teacher_inputs(prompts, responses, mask, total_budget=6, pad_id=PAD)
    ids, att = tensors["teacher_input_ids"], tensors["teacher_attention_mask"]
    assert ids[0][att[0].bool()].tolist() == [2, 3, 4, 21, 22, PAD]
    assert ids[1][att[1].bool()].tolist() == [8, 31, 32, 33, 34, 35]
    assert stats["teacher_prompt_truncated_tokens"].tolist() == [1.0, 3.0]
    assert stats["teacher_prompt_tokens_after_trunc"].tolist() == [3.0, 1.0]
    _check_alignment(tensors, responses, mask)


def test_rejects_bad_response_mask():
    responses, mask = _rows([[1, 2, 3]], 4)
    holed = mask.clone()
    holed[0, 1] = 0
    with pytest.raises(ValueError):
        pack_teacher_inputs([[9]], responses, holed, total_budget=100, pad_id=PAD)
    with pytest.raises(ValueError):
        pack_teacher_inputs([[9]], responses, mask[:, :3], total_budget=100, pad_id=PAD)
