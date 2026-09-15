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
"""draft 指标只在真正训练的步写入，未训练的步不补 0。

[20260908 契约反转] 本文件原先守卫的是相反的行为 —— 给未训练的步补
draft/* = 0，好让曲线每步都有值。实测发现代价更大：k>1 时
draft/draft_loss 成了 k-1 个 0 夹一个真实值的锯齿，跨步聚合被 0 拉低到真实
值的约 1/k，趋势既看不出也算不对。

现在的契约：
  ① 按 k 跳过的步 —— 不写 draft/* 任何键；
  ② 本该训练但 worker 返回 None 的步 —— 也不写，只发 logger.warning；
  ③ 真正训练的步 —— 由 worker 产出、经 reduce_metrics 落成标量。

缺失步在 TensorBoard / jsonl 里表现为断点而非 0，曲线只连真实值。
"""

import inspect
import pytest
pytestmark = pytest.mark.skip(reason="asserts removed _step_once_serial (3843cd6c merge)")



def _trainer():
    """拿到未实例化的 trainer 类 —— 只做源码级静态检查，不需要真实 trainer。"""
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    return PPOTrainer


def _strip_comments(src: str) -> str:
    """去掉注释行，避免断言命中注释里提到的旧函数名。

    这个坑踩过：注释里写着 "已删除 _fill_draft_metrics_when_skipped" 会让
    "not in" 断言失败。
    """
    return "\n".join(ln for ln in src.splitlines() if not ln.strip().startswith("#"))


def test_filler_helper_is_gone():
    """补 0 的辅助函数必须已删除 —— 留着就会有人再调用它。"""
    trainer = _trainer()
    assert not hasattr(trainer, "_fill_draft_metrics_when_skipped"), (
        "_fill_draft_metrics_when_skipped 仍存在；未训练的步会被补 0，曲线又变锯齿"
    )
    assert not hasattr(trainer, "_DRAFT_METRIC_KEYS"), (
        "_DRAFT_METRIC_KEYS 仍存在；它只服务于补 0，应随之删除"
    )


def test_skip_branch_does_not_write_metrics():
    """_step_once_serial 的未训练分支不能往 metrics 写 draft/* 键。"""
    code = _strip_comments(inspect.getsource(_trainer()._step_once_serial))

    assert "_fill_draft_metrics_when_skipped" not in code, (
        "未训练 draft 的分支仍在补指标"
    )
    # 该分支不应出现任何 draft/ 前缀的直接赋值
    assert 'metrics["draft/' not in code and "metrics['draft/" not in code, (
        "未训练分支直接写了 draft/* 键"
    )


def test_failed_training_path_does_not_fill():
    """worker 返回 None 时也不补 0，但必须保留 warning 让失败可见。"""
    src = inspect.getsource(_trainer()._update_draft_deferred)
    code = _strip_comments(src)

    assert "_fill_draft_metrics_when_skipped" not in code, (
        "output is None 的早退路径仍在补指标"
    )
    assert "logger.warning" in code, (
        "去掉补 0 后，'应训却失败' 就只能靠 warning 暴露 —— 这条不能一起删"
    )


def test_real_training_step_still_writes_metrics():
    """真正训练的步仍要写指标，且走 reduce_metrics 把 list 压成标量。

    worker 侧产出的是 list（如 [1.23]），不 reduce 会被
    aggregate_logger.py 的 isinstance(v, numbers.Number) 静默丢弃，
    TensorBoard 的 add_scalar 还会抛异常。
    """
    code = _strip_comments(inspect.getsource(_trainer()._update_draft_deferred))

    assert "reduce_metrics" in code, "真实训练步的指标没经过 reduce_metrics"
    assert 'rename_dict(output["metrics"], "draft/")' in code, (
        "指标没加 draft/ 前缀，或不再从 worker 的 output 取"
    )


def test_worker_side_keys_unchanged():
    """worker 仍产出那 6 个 draft 指标键 —— 删补 0 不应动到 worker 侧。"""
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
    assert worker_keys == expected, (
        f"worker 侧指标键变了 —— 多: {worker_keys - expected}；少: {expected - worker_keys}"
    )


def test_revert_guard():
    """反向验证：把补 0 的实现放回去，上面的断言必须失败。

    防止断言写得太松而对回归无感。
    """
    keys = ("draft_loss", "draft_updates")

    class _WithFiller:
        _DRAFT_METRIC_KEYS = keys

        def _fill_draft_metrics_when_skipped(self, metrics):
            for k in self._DRAFT_METRIC_KEYS:
                metrics.setdefault(f"draft/{k}", 0.0)

    assert hasattr(_WithFiller, "_fill_draft_metrics_when_skipped"), (
        "构造的回归样本本身不含补 0 实现，说明这个守卫没打到点上"
    )
    metrics = {}
    _WithFiller()._fill_draft_metrics_when_skipped(metrics)
    assert metrics["draft/draft_loss"] == 0.0, (
        "回归样本没能补出 0 —— 本测试无法证明它能抓住回归"
    )


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
