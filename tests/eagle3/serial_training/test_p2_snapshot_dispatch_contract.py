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
'Verify the teacher snapshot dispatch contract.'

import inspect

import pytest

def test_empty_dispatch_output_survives_the_real_collect_path():

    from verl.protocol import BatchData
    from verl.single_controller.base.decorator import _concat_data_proto_or_future
    from verl.workers.engine_workers import _empty_dispatch_output

    outputs = [_empty_dispatch_output() for _ in range(4)]

    assert BatchData(outputs).is_concatable()
    merged = _concat_data_proto_or_future(outputs)
    assert merged is not None

def test_none_would_fail_the_collect_assert():

    from verl.protocol import BatchData

    assert not BatchData([None, None]).is_concatable()

def test_snapshot_has_no_bare_none_return():

    from verl.workers import engine_workers

    src = inspect.getsource(engine_workers.ActorRolloutRefWorker.snapshot_draft_teacher)
    code_lines = [ln for ln in src.splitlines() if not ln.strip().startswith("#")]

    returns = [ln.strip() for ln in code_lines if ln.strip().startswith("return")]
    assert returns
    for r in returns:
        assert r != "return None"

def test_all_return_paths_are_reachable_and_concatable(monkeypatch):

    from verl.protocol import BatchData
    from verl.workers import engine_workers

    import torch
    from tensordict import TensorDict

    from verl.utils import tensordict_utils as tu

    fn = engine_workers.ActorRolloutRefWorker.snapshot_draft_teacher
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__

    data = TensorDict({"x": torch.zeros(2, 2)}, batch_size=[2])
    tu.assign_non_tensor_data(data, "global_steps", 7)

    worker = object.__new__(engine_workers.ActorRolloutRefWorker)
    engine_off = type("E", (), {"_eagle3": None})()
    worker.actor = type("A", (), {"engine": engine_off})()
    out_early = fn(worker, data)
    assert BatchData([out_early]).is_concatable()

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    calls = []
    monkeypatch.setattr(
        "verl.models.eagle3.deferred_training.refresh_frozen_teacher_head",
        lambda eng, global_step=None: calls.append(global_step),
    )
    monkeypatch.setattr(
        "verl.models.eagle3.deferred_training.refresh_frozen_draft_embedding",
        lambda eng, global_step=None: True,
    )

    engine_on = type(
        "E",
        (),
        {
            "_eagle3": type("S", (), {"enabled": True})(),
            "eval_mode": lambda self, **kw: _Ctx(),
        },
    )()
    worker2 = object.__new__(engine_workers.ActorRolloutRefWorker)
    worker2.actor = type("A", (), {"engine": engine_on})()
    out_done = fn(worker2, data)

    assert calls == [7]
    assert BatchData([out_done]).is_concatable()

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
