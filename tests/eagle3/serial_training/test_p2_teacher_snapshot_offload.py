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
'Verify snapshot behavior with policy offload.'

import inspect

import pytest

class _FakeEngineCtx:
    '_FakeEngineCtx test support.'

    def __init__(self, engine, mode):
        self.engine = engine
        self.mode = mode

    def __enter__(self):
        self.engine.events.append(f"enter:{self.mode}")
        self.engine.param_device = "npu"
        if self.mode == "train":
            self.engine.optimizer_device = "npu"
        return self

    def __exit__(self, *exc):
        self.engine.events.append(f"exit:{self.mode}")
        self.engine.param_device = "cpu"
        self.engine.optimizer_device = "cpu"
        return False

class _FakeEngine:
    '_FakeEngine test support.'

    def __init__(self):
        self.events = []
        self.param_device = "cpu"
        self.optimizer_device = "cpu"
        self._eagle3 = type("S", (), {"enabled": True})()
        self.module = object()

    def eval_mode(self, **kw):
        return _FakeEngineCtx(self, "eval")

    def train_mode(self, **kw):
        return _FakeEngineCtx(self, "train")

def test_snapshot_reads_lm_head_while_params_are_on_device(monkeypatch):

    from verl.workers import engine_workers

    engine = _FakeEngine()
    seen = {}

    def _fake_teacher_refresh(eng, global_step=None):
        seen["teacher"] = (eng.param_device, global_step)
        return None

    def _fake_embedding_refresh(eng, global_step=None):
        seen["embedding"] = (eng.param_device, global_step)
        return True

    monkeypatch.setattr(
        "verl.models.eagle3.deferred_training.refresh_frozen_teacher_head",
        _fake_teacher_refresh,
    )
    monkeypatch.setattr(
        "verl.models.eagle3.deferred_training.refresh_frozen_draft_embedding",
        _fake_embedding_refresh,
    )

    worker = object.__new__(engine_workers.ActorRolloutRefWorker)
    worker.actor = type("A", (), {"engine": engine})()

    import torch
    from tensordict import TensorDict

    from verl.utils import tensordict_utils as tu

    data = TensorDict({"x": torch.zeros(2, 2)}, batch_size=[2])
    tu.assign_non_tensor_data(data, "global_steps", 3)

    fn = engine_workers.ActorRolloutRefWorker.snapshot_draft_teacher
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    fn(worker, data)

    assert seen == {
        "embedding": ("npu", 3),
        "teacher": ("npu", 3),
    }
    assert engine.events == ["enter:eval", "exit:eval"]

def test_worker_has_no_engine_attribute_directly():

    from verl.workers import engine_workers

    worker = object.__new__(engine_workers.ActorRolloutRefWorker)
    assert not hasattr(worker, "engine")

def test_snapshot_draft_teacher_uses_engine_not_self_engine():

    from verl.workers import engine_workers
    import re

    src = inspect.getsource(engine_workers.ActorRolloutRefWorker.snapshot_draft_teacher)
    lines = [ln for ln in src.splitlines() if not ln.strip().startswith("#")]
    code = "\n".join(lines)

    assert "engine = getattr(self.actor" in code or "engine = self.actor.engine" in code
    assert "engine.eval_mode(" in code

    bad_pattern = re.compile(r"\bself\.engine\b")
    matches = bad_pattern.findall(code)
    assert not matches

def test_uses_eval_mode_not_train_mode():

    from verl.workers import engine_workers

    src = inspect.getsource(engine_workers.ActorRolloutRefWorker.snapshot_draft_teacher)
    code = "\n".join(
        ln for ln in src.splitlines() if not ln.strip().startswith("#")
    )
    assert "with engine.eval_mode()" in code
    assert "train_mode" not in code

@pytest.mark.parametrize(
    "refresh_name",
    ["refresh_frozen_draft_embedding", "refresh_frozen_teacher_head"],
)
def test_refresh_is_not_called_bare(refresh_name):

    from verl.workers import engine_workers

    src = inspect.getsource(engine_workers.ActorRolloutRefWorker.snapshot_draft_teacher)
    mode_start = src.index("with engine.eval_mode()")
    refresh = src.index(f"{refresh_name}(", mode_start)
    mode_end = src.index("return _empty_dispatch_output()", refresh)
    assert mode_start < refresh < mode_end

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
