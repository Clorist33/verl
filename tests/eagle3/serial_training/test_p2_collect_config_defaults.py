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
'Verify collection configuration defaults.'

import pytest

def _config_with(**overrides):

    from verl.workers.engine_workers import ActorRolloutRefWorker

    worker = object.__new__(ActorRolloutRefWorker)
    worker.actor_config = type("C", (), dict(overrides))()
    return ActorRolloutRefWorker._eagle3_collect_config(worker, 7)

def test_empty_config_falls_back_to_collect_plan_defaults():
    from verl.models.eagle3 import collect_plan as cp

    cfg = _config_with()
    assert cfg["window_train_rows"] == cp.DEFAULT_WINDOW_TRAIN_ROWS
    assert cfg["window_mode"] == cp.DEFAULT_WINDOW_MODE
    assert cfg["sample_rate"] == cp.DEFAULT_SAMPLE_RATE
    assert cfg["max_samples_per_replica"] == cp.DEFAULT_MAX_SAMPLES_PER_REPLICA
    assert cfg["max_tokens_per_replica"] == cp.DEFAULT_MAX_TOKENS_PER_REPLICA

@pytest.mark.parametrize(
    "const_name,cfg_key",
    [
        ("DEFAULT_WINDOW_TRAIN_ROWS", "window_train_rows"),
        ("DEFAULT_MAX_SAMPLES_PER_REPLICA", "max_samples_per_replica"),
        ("DEFAULT_MAX_TOKENS_PER_REPLICA", "max_tokens_per_replica"),
    ],
)
def test_fallback_tracks_the_constant(monkeypatch, const_name, cfg_key):

    from verl.models.eagle3 import collect_plan as cp

    sentinel = 4242
    monkeypatch.setattr(cp, const_name, sentinel)
    assert _config_with()[cfg_key] == sentinel

def test_explicit_values_win_over_defaults():

    cfg = _config_with(
        draft_collect_window_train_rows=256,
        draft_collect_window_mode="random",
        draft_collect_sample_rate=0.5,
        draft_collect_max_samples_per_replica=64,
        draft_collect_max_tokens_per_replica=65536,
    )
    assert cfg["window_train_rows"] == 256
    assert cfg["window_mode"] == "random"
    assert cfg["sample_rate"] == 0.5
    assert cfg["max_samples_per_replica"] == 64
    assert cfg["max_tokens_per_replica"] == 65536

def test_explicit_none_still_falls_back():

    from verl.models.eagle3 import collect_plan as cp

    cfg = _config_with(
        draft_collect_max_samples_per_replica=None,
        draft_collect_window_mode=None,
    )
    assert cfg["max_samples_per_replica"] == cp.DEFAULT_MAX_SAMPLES_PER_REPLICA
    assert cfg["window_mode"] == cp.DEFAULT_WINDOW_MODE

def test_no_literal_defaults_left_in_the_resolver():

    import inspect

    from verl.workers.engine_workers import ActorRolloutRefWorker

    src = inspect.getsource(ActorRolloutRefWorker._eagle3_collect_config)
    code = "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith("#"))
    for literal in ("512", "16384", '"front"', "1.0"):
        assert literal not in code

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
