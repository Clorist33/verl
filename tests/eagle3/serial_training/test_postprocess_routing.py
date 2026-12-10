'Verify EAGLE3 postprocess routing.'

import inspect

import pytest

from verl.models.mcore import eagle3_patch

class _FakeGPT:
    '_FakeGPT test support.'

    share_embeddings_and_output_weights = False
    post_process = False

    def __init__(self, **flags):
        self.calls = []
        for k, v in flags.items():
            setattr(self, k, v)

    def _eagle3_collect_features_step(self, *a, **kw):
        self.calls.append("collect")
        return "collect-logits"

    def _eagle3_actor_only_step(self, *a, **kw):
        self.calls.append("actor_only")
        return "actor-logits"

_HIDDEN = object()   # stand-in for the hidden_states tensor handed to the router

def _route(**flags):

    fake = _FakeGPT(**flags)
    out = eagle3_patch._megatron_gptmodel_postprocess_eagle3(
        fake,
        hidden_states=_HIDDEN,
        input_ids=None,
        position_ids=None,
        labels=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
    )
    assert len(fake.calls) <= 1
    return out, fake.calls

def test_collect_only_routes_to_feature_collection():

    out, calls = _route(_eagle3_collect_only=True, _eagle3_enable_draft_training=False)
    assert calls == ["collect"]
    assert out == "collect-logits"

def test_collect_only_wins_over_enable_draft_training():

    out, calls = _route(_eagle3_collect_only=True, _eagle3_enable_draft_training=True)
    assert calls == ["collect"]

def test_draft_training_disabled_routes_to_actor_only():

    out, calls = _route(_eagle3_collect_only=False, _eagle3_enable_draft_training=False)
    assert calls == ["actor_only"]
    assert out == "actor-logits"

def test_missing_flag_raises_instead_of_guessing_a_mode():

    with pytest.raises(RuntimeError, match="_eagle3_enable_draft_training is missing"):
        _route()

    with pytest.raises(RuntimeError, match="_eagle3_enable_draft_training is missing"):
        _route(_eagle3_collect_only=True)

def test_in_forward_draft_path_is_reachable_only_when_flag_is_true():

    out, calls = _route(_eagle3_enable_draft_training=True)
    assert calls == []
    assert out == _HIDDEN

def test_train_draft_only_no_longer_affects_routing():

    _, calls = _route(_eagle3_train_draft_only=True, _eagle3_enable_draft_training=False)
    assert calls == ["actor_only"]

    out, calls = _route(_eagle3_train_draft_only=True, _eagle3_enable_draft_training=True)
    assert calls == []
    assert out == _HIDDEN

def test_routing_source_mentions_no_dead_flag():

    src = inspect.getsource(eagle3_patch._megatron_gptmodel_postprocess_eagle3)
    assert "train_draft_only" not in src

def test_patch_binds_only_live_branch_methods():

    patch_src = inspect.getsource(eagle3_patch.patch_eagle3_postprocess)
    unpatch_src = inspect.getsource(eagle3_patch.unpatch_eagle3_postprocess)
    assert "_eagle3_draft_training_step" not in patch_src
    assert "_eagle3_draft_training_step" not in unpatch_src
    assert not hasattr(eagle3_patch, "_eagle3_draft_training_step")
