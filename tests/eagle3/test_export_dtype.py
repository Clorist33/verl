import torch

from verl.models.eagle3.engine_support import _cast_draft_export_tensor, _is_shared_draft_weight


def test_draft_export_casts_floating_weights_to_requested_dtype():
    weight = torch.randn(4, 4, dtype=torch.float32)

    exported = _cast_draft_export_tensor(weight, torch.bfloat16)

    assert exported.dtype == torch.bfloat16


def test_draft_export_preserves_d2t_integer_mapping_exactly():
    d2t = torch.tensor([0, 257, 259, 50_001, 119_669], dtype=torch.int64)

    exported = _cast_draft_export_tensor(d2t, torch.bfloat16)

    assert exported.dtype == torch.int64
    assert torch.equal(exported, d2t)


def test_draft_export_preserves_t2d_boolean_mapping():
    t2d = torch.tensor([True, False, True, False], dtype=torch.bool)

    exported = _cast_draft_export_tensor(t2d, torch.bfloat16)

    assert exported.dtype == torch.bool
    assert torch.equal(exported, t2d)


def test_draft_export_excludes_target_shared_embedding():
    assert _is_shared_draft_weight("embed_tokens.weight")
    assert not _is_shared_draft_weight("lm_head.weight")
