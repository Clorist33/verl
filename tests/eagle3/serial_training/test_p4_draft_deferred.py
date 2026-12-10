# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
'Verify deferred draft training resource ownership.'

import inspect

class _FakeEngine:
    '_FakeEngine test support.'

    def __init__(self, is_src_rank=True):
        self.mode_calls = []
        self._is_src_rank = is_src_rank
        self._eagle3 = None
        self.module = object()

    def train_mode(self, **kw):
        self.mode_calls.append(("train_mode", kw))
        raise AssertionError("Unexpected test result")

    def eval_mode(self, **kw):
        self.mode_calls.append(("eval_mode", kw))
        raise AssertionError("Unexpected test result")

    def is_mp_src_rank_with_outputs(self):
        return self._is_src_rank

def _make_worker(engine):

    from verl.workers import engine_workers

    worker = object.__new__(engine_workers.ActorRolloutRefWorker)
    worker.actor = type("A", (), {"engine": engine})()
    worker.actor_config = type(
        "C",
        (),
        {
            "draft_ppo_micro_batch_size_per_gpu": 8,
            "draft_steps_per_trigger": 10,
            "draft_train_batch_size_per_gpu": 4,
        },
    )()
    return worker

def _unwrapped(name):

    from verl.workers import engine_workers

    fn = getattr(engine_workers.ActorRolloutRefWorker, name)
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn

def _batch(global_step):
    import torch
    from tensordict import TensorDict

    from verl.utils import tensordict_utils as tu

    data = TensorDict({"x": torch.zeros(2, 2)}, batch_size=[2])
    tu.assign_non_tensor_data(data, "global_steps", global_step)
    return data

def _attach_store(engine):

    from verl.models.eagle3.feature_store import DraftFeatureStore

    store = DraftFeatureStore(max_records=8)
    engine._eagle3 = type("S", (), {"enabled": True, "feature_store": store})()
    return store

def test_trains_without_entering_any_mode_context(monkeypatch):

    engine = _FakeEngine(is_src_rank=True)
    _attach_store(engine)
    seen = {}

    def _fake_train(eng, store, **kw):
        seen["engine_id"] = id(eng)
        seen["global_step"] = kw.get("global_step")
        seen["steps_per_trigger"] = kw.get("steps_per_trigger")
        seen["batch_size_per_gpu"] = kw.get("batch_size_per_gpu")
        return {"losses": [0.1, 0.2], "num_windows": 3}

    monkeypatch.setattr(
        "verl.models.eagle3.deferred_training.train_draft_from_store", _fake_train
    )

    worker = _make_worker(engine)
    result = _unwrapped("update_draft_deferred")(worker, _batch(5))

    assert engine.mode_calls == []

    assert seen["engine_id"] == id(engine)
    assert seen["global_step"] == 5
    assert seen["steps_per_trigger"] == 10
    assert seen["batch_size_per_gpu"] == 4

    from verl.utils import tensordict_utils as tu

    metrics = tu.get_non_tensor_data(result, "metrics", {})
    assert metrics["draft_updates"] == [2.0]
    assert metrics["draft_windows"] == [3.0]

def test_global_step_recorded_on_engine_for_weight_sync_guard(monkeypatch):

    engine = _FakeEngine()
    _attach_store(engine)
    monkeypatch.setattr(
        "verl.models.eagle3.deferred_training.train_draft_from_store",
        lambda eng, store, **kw: {"losses": [0.5], "num_windows": 1},
    )

    worker = _make_worker(engine)
    _unwrapped("update_draft_deferred")(worker, _batch(11))

    assert getattr(engine, "_eagle3_last_global_step", None) == 11

def test_returns_none_on_non_src_rank(monkeypatch):

    engine = _FakeEngine(is_src_rank=False)
    _attach_store(engine)
    called = []

    def _fake_train(eng, store, **kw):
        called.append(True)
        return {"losses": [0.1], "num_windows": 1}

    monkeypatch.setattr(
        "verl.models.eagle3.deferred_training.train_draft_from_store", _fake_train
    )

    worker = _make_worker(engine)
    result = _unwrapped("update_draft_deferred")(worker, _batch(5))

    assert called
    assert result is None

def test_returns_none_when_eagle3_disabled():

    engine = _FakeEngine()
    engine._eagle3 = None

    worker = _make_worker(engine)
    result = _unwrapped("update_draft_deferred")(worker, _batch(5))

    assert result is None
    assert engine.mode_calls == []

def test_source_avoids_self_engine_and_mode_context():

    import re

    from verl.workers import engine_workers

    src = inspect.getsource(engine_workers.ActorRolloutRefWorker.update_draft_deferred)
    code = "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith("#"))

    assert "engine = self.actor.engine" in code or "engine = getattr(self.actor" in code
    assert "engine.is_mp_src_rank_with_outputs()" in code
    assert not re.findall(r"\bself\.engine\b", code)
    assert "train_mode(" not in code
    assert "eval_mode(" not in code

if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
