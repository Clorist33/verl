"""_postprocess 路由 + 标志链契约。

替代已冻结的 test_stage3/test_stage4（那两个断言 v1/v2 的 train_draft_only 接口存在）。
这里测的是 v3 删掉该标志之后的实际路由行为：路由只由 _eagle3_collect_only 和
_eagle3_enable_draft_training 两个标志决定，且驱动侧生产的标志键与 worker 侧消费的
键必须一致 —— 一边加、一边没读，会让串行模式静默失效（标志读不到就默认 True，
draft 会在 policy 前向里被训，而 v3 期望它在 update_actor 之后单独训）。
"""

import inspect

import pytest

from verl.models.mcore import eagle3_patch


class _FakeGPT:
    """只实现路由需要的三个方法，记录哪条分支被走到。"""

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

    def _eagle3_parallel_training(self, *a, **kw):
        self.calls.append("parallel")
        return "parallel-logits"


def _route(**flags):
    """按真实签名调一次路由入口，返回 (返回值, 走到的分支)。"""
    fake = _FakeGPT(**flags)
    out = eagle3_patch._megatron_gptmodel_postprocess_eagle3(
        fake,
        hidden_states=None,
        input_ids=None,
        position_ids=None,
        labels=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
    )
    assert len(fake.calls) == 1, f"应恰好走一条分支，实际 {fake.calls}"
    return out, fake.calls[0]


# ---------------------------- 三条分支 ----------------------------


def test_collect_only_routes_to_feature_collection():
    """v3 采集步：挂在 compute_log_prob 那次前向上，只采 hidden 不训 draft。"""
    out, branch = _route(_eagle3_collect_only=True, _eagle3_enable_draft_training=False)
    assert branch == "collect"
    assert out == "collect-logits"


def test_collect_only_wins_over_enable_draft_training():
    """采集闸是第一分支：即便 enable_draft_training 为真也不该训 draft。

    v3 里两者不会同时为真，但顺序写反的话采集步会退化成并行训练（在采集的前向里
    真训 draft），是静默的行为改变，所以把优先级钉住。
    """
    out, branch = _route(_eagle3_collect_only=True, _eagle3_enable_draft_training=True)
    assert branch == "collect"


def test_draft_training_disabled_routes_to_actor_only():
    """v3 actor 训练步：draft 不参与 policy 前向。"""
    out, branch = _route(_eagle3_collect_only=False, _eagle3_enable_draft_training=False)
    assert branch == "actor_only"
    assert out == "actor-logits"


def test_default_routes_to_parallel_training():
    """两个标志都缺省时走并行（原有行为）。

    缺省即并行很重要：标志靠 getattr 从模型实例上读，没挂上就是并行。串行模式
    依赖 forward_step 每次前向都重新挂，漏挂不会报错、只会静默退回并行。
    """
    out, branch = _route()
    assert branch == "parallel"
    assert out == "parallel-logits"


# ------------------------ train_draft_only 已彻底移除 ------------------------


def test_train_draft_only_no_longer_affects_routing():
    """挂上 v1/v2 的旧标志也不该改变路由 —— 它已经没有消费者。

    这条防的是"删了消费者但漏删生产者"：如果哪天有人把 _eagle3_train_draft_only
    重新挂回模型实例，路由不该有任何反应。
    """
    _, branch = _route(_eagle3_train_draft_only=True, _eagle3_enable_draft_training=False)
    assert branch == "actor_only"

    _, branch = _route(_eagle3_train_draft_only=True)
    assert branch == "parallel"


def test_routing_source_mentions_no_dead_flag():
    """路由函数源码里不该再出现 train_draft_only。"""
    src = inspect.getsource(eagle3_patch._megatron_gptmodel_postprocess_eagle3)
    assert "train_draft_only" not in src


def test_patch_binds_only_live_branch_methods():
    """patch/unpatch 不该再引用已删的 _eagle3_draft_training_step。"""
    patch_src = inspect.getsource(eagle3_patch.patch_eagle3_postprocess)
    unpatch_src = inspect.getsource(eagle3_patch.unpatch_eagle3_postprocess)
    assert "_eagle3_draft_training_step" not in patch_src
    assert "_eagle3_draft_training_step" not in unpatch_src
    assert not hasattr(eagle3_patch, "_eagle3_draft_training_step")
