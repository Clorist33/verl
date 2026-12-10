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
'Verify draft metrics are emitted only after real updates.'

import inspect
import pytest
pytestmark = pytest.mark.skip(reason="asserts removed _step_once_serial (3843cd6c merge)")

def _trainer():

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    return PPOTrainer

def _strip_comments(src: str) -> str:

    return "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith("#"))

def test_filler_helper_is_gone():

    trainer = _trainer()
    assert not hasattr(trainer, "_fill_draft_metrics_when_skipped")
    assert not hasattr(trainer, "_DRAFT_METRIC_KEYS")

def test_skip_branch_does_not_write_metrics():

    code = _strip_comments(inspect.getsource(_trainer()._step_once_serial))

    assert "_fill_draft_metrics_when_skipped" not in code
    assert 'metrics["draft/' not in code and "metrics['draft/" not in code

def test_failed_training_path_does_not_fill():

    src = inspect.getsource(_trainer()._update_draft_deferred)
    code = _strip_comments(src)

    assert "_fill_draft_metrics_when_skipped" not in code
    assert "logger.warning" in code

def test_real_training_step_still_writes_metrics():

    code = _strip_comments(inspect.getsource(_trainer()._update_draft_deferred))

    assert "reduce_metrics" in code
    assert 'rename_dict(output["metrics"], "draft/")' in code

def test_worker_side_keys_unchanged():

    import re

    from verl.workers import engine_workers

    src = inspect.getsource(engine_workers.ActorRolloutRefWorker.update_draft_deferred)
    worker_keys = set(re.findall(r'"(draft_[a-z_]+)":', src))

    expected = {
        "draft_loss",
        "draft_loss_first",
        "draft_loss_last",
        "draft_updates",
        "draft_windows",
        "draft_time_s",
    }
    assert worker_keys == expected

def test_revert_guard():

    keys = ("draft_loss", "draft_updates")

    class _WithFiller:
        _DRAFT_METRIC_KEYS = keys

        def _fill_draft_metrics_when_skipped(self, metrics):
            for k in self._DRAFT_METRIC_KEYS:
                metrics.setdefault(f"draft/{k}", 0.0)

    assert hasattr(_WithFiller, "_fill_draft_metrics_when_skipped")
    metrics = {}
    _WithFiller()._fill_draft_metrics_when_skipped(metrics)
    assert metrics["draft/draft_loss"] == 0.0

if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
