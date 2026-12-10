# EAGLE3 Deferred Training Tests

These tests cover online EAGLE3 draft training during PPO.

## Run

```bash
cd /home/t00972278/verl
python3 -m pytest tests/eagle3/serial_training/ -q
```

Run one file with:

```bash
python3 -m pytest tests/eagle3/serial_training/test_p0_collect_plan.py -v
```

Use `pytest`; do not execute test files directly.

## Data Flow

```text
rollout
  -> compute_log_prob (collect features on draft steps)
  -> snapshot teacher and draft embedding
  -> update_actor
  -> update_draft_deferred
```

The old-log-prob forward stores detached features in a host-side, single-step store.
Draft training runs after the actor update and uses a frozen teacher-head snapshot.

## Coverage

| Area | Representative tests |
|---|---|
| Collection | `test_p0_collect_plan.py`, `test_p4_collect_step.py` |
| Storage and alignment | `test_p1_feature_store.py`, `test_p1_alignment_e2e.py` |
| Forward routing | `test_postprocess_routing.py`, `test_draft_flag_always_injected.py` |
| Teacher snapshots | `test_p2_frozen_teacher.py`, `test_p2_teacher_snapshot_offload.py` |
| Deferred training | `test_p3_deferred_training.py`, `test_p4_draft_deferred.py` |
| Scheduling and metrics | `test_p5_step_flow.py`, `test_dual_step_tracking.py` |
| End-to-end flow | `test_e2e_serial_training.py` |

`tests/eagle3/real_machine_smoke.py` requires the NPU runtime and its hardware dependencies.
