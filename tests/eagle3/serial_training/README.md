# EAGLE3 串行训练测试

EAGLE3 在 RL 训练过程中在线训练 draft 模型（串行 v3）的测试。

## 运行

```bash
cd /home/t00972278/verl
python3 -m pytest tests/eagle3/serial_training/ -q          # 全部
python3 -m pytest tests/eagle3/serial_training/test_p0_collect_plan.py -v   # 单个文件
```

全部是 pytest 文件，不要用 `python <file>.py` 直接跑。

## v3 的数据流

理解测试分组前先理解这条链 —— 每组测试对应链上的一段：

```
rollout ──► compute_log_prob 前向（顺带采特征）──► update_actor ──► update_draft_deferred
                    │                                                      │
              collect_only 闸门                                      从 store 训 draft
              hidden ──► FeatureStore（host）                        teacher 由冻结 lm_head 重建
```

关键点：draft 不在 policy 前向里训练。采集搭 `compute_log_prob` 那次前向的车，
真正的训练在 `update_actor` 返回之后单独跑，两者都不需要额外前向。

## 测试分组

### 采集（collect）

| 文件 | 覆盖 |
|---|---|
| `test_p0_collect_plan.py` | 采集计划：窗口划分、token 预算 |
| `test_p2_collect_config_defaults.py` | 采集面板 fallback 跟随 `collect_plan.DEFAULT_*` |
| `test_p4_collect_step.py` | 从 `loss_mask` 推长度 + collect-only 路由 |
| `test_p1_feature_store.py` | FeatureStore 存取、gather-then-slice |
| `test_p1_alignment_e2e.py` | token/hidden 配对对齐（配错一位 loss 会从 0.87 跳到 9.28） |

### 路由与标志

| 文件 | 覆盖 |
|---|---|
| `test_postprocess_routing.py` | `_postprocess` 三条分支路由、`collect_only` 优先级、标志缺省即并行 |
| `test_serial_fallback_when_no_draft_train.py` | `enable_train=False` 时回落到并行（原版 PPO）主干 |
| `test_p5_step_flow.py` | v3 单步流程语义 |

### 延后训练（deferred）

| 文件 | 覆盖 |
|---|---|
| `test_p3_deferred_training.py` | record 分批 + 延后训练编排 |
| `test_p4_draft_deferred.py` | `update_draft_deferred` 的 engine 访问方式、"不进 mode 上下文"约束 |
| `test_p2_frozen_teacher.py` | 冻结 lm_head 副本重建 teacher 的一致性 |
| `test_p2_teacher_snapshot_offload.py` | `snapshot_draft_teacher` 必须在 engine 的 mode 上下文内读 lm_head |
| `test_p2_snapshot_dispatch_contract.py` | 快照返回值满足 dispatch 的 collect 契约 |
| `test_p2_global_step_unwrap.py` | `global_steps` 以 NonTensorStack 到达 worker 时不崩 |

### 指标与显示

| 文件 | 覆盖 |
|---|---|
| `test_dual_step_tracking.py` | actor / draft 双步数追踪 |
| `test_draft_metrics_continuity.py` | draft 指标只在真正训练的步写入，不给未训练的步补 0 |
| `test_draft_batch_size_decoupling.py` | draft batch size 与 PPO batch size 解耦 |
| `test_progress_bar_display.py` | 进度条显示 |

### 端到端与回归

| 文件 | 覆盖 |
|---|---|
| `test_e2e_serial_training.py` | 串行训练端到端 |
| `test_p0_fixes.py` | v3 配置校验 + DP 就绪同步 |

### 早期阶段测试（stage）

`test_stage1.py`（调度器与路由）、`test_stage2.py`（worker 层接口）保留可用。

## 已知失败

以下失败**先于**当前整理工作存在，不是这批改动引入的（对照基线 226da523 逐项一致）：

| 文件 | 状况 |
|---|---|
| `test_stage5.py` | 7 error。依赖 `transformer_impl` / `MegatronEngineWithLMHead` 两个 fixture，本目录没有 conftest.py 提供 |
| `test_serial_fallback_when_no_draft_train.py` | 7 failed |
| `test_progress_bar_display.py` | 2 failed |
| `test_p2_teacher_snapshot_offload.py` | 2 failed |
| `test_dual_step_tracking.py` | 2 failed |
| `test_p2_snapshot_dispatch_contract.py` | 1 failed |
| `test_e2e_serial_training.py` | 1 failed |

合计 15 failed / 7 error。整理代码时以这组数字为基线，新改动不应让它变大。

`tests/eagle3/real_machine_smoke.py` 另有 11 项需要 `transformer_engine`（NPU 真机才有），
在开发机上必然失败。

## 已删除的测试

`test_stage3.py` / `test_stage4.py` 断言 v1/v2 独立 Draft 步的接口存在
（`train_draft_only` 路由、`_eagle3_draft_training_step`）。v3 取消了 Actor 步 /
Draft 步分流，这些接口已删除，两个文件随之删除。其路由职责由
`test_postprocess_routing.py` 承担。
