#!/usr/bin/env python3
'Test the draft training scheduler.'

import pytest
import pytest
pytestmark = pytest.mark.skip(reason="asserts removed _step_once_parallel/_step_once_serial (3843cd6c merge)")

pytest.skip(
    "v1/v2 serial-training tests frozen: the APIs under test are commented out (P3-DEAD)",
    allow_module_level=True,
)

import sys
sys.path.insert(0, '/home/t00972278/verl')

def test_serial_training_scheduler():

    from verl.trainer.ppo.v1.trainer_base import SerialTrainingScheduler

    scheduler = SerialTrainingScheduler(k=5)

    expected_pattern = [
        (0, True, False),   # Actor
        (1, True, False),   # Actor
        (2, True, False),   # Actor
        (3, True, False),   # Actor
        (4, True, False),   # Actor
        (5, False, True),   # Draft
        (6, True, False),
        (7, True, False),   # Actor
        (8, True, False),   # Actor
        (9, True, False),   # Actor
        (10, True, False),  # Actor
        (11, False, True),  # Draft
    ]

    all_passed = True
    for step, expected_actor, expected_draft in expected_pattern:
        actual_actor = scheduler.should_train_actor(step)
        actual_draft = scheduler.should_train_draft(step)

        status = "✓" if (actual_actor == expected_actor and actual_draft == expected_draft) else "✗"
        if status == "✗":
            all_passed = False

        mode = "Actor" if actual_actor else "Draft"

    assert all_passed

def test_method_existence():

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    methods = [
        '_is_serial_training_enabled',
        '_step_once_parallel',
        '_step_once_serial',
        '_update_draft',
    ]

    for method_name in methods:
        assert hasattr(PPOTrainer, method_name), method_name

def test_routing_logic():

    import inspect
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    sig = inspect.signature(PPOTrainer._step_once)
    params = list(sig.parameters.keys())
    expected_params = ['self', 'metrics', 'timing_raw', 'sample_batch_size']

    assert params == expected_params

    for method_name in ['_step_once_parallel', '_step_once_serial']:
        method = getattr(PPOTrainer, method_name)
        sig = inspect.signature(method)
        params = list(sig.parameters.keys())

        assert params == expected_params

if __name__ == '__main__':
    try:
        test_serial_training_scheduler()
        test_method_existence()
        test_routing_logic()

    except Exception as e:

        import traceback
        traceback.print_exc()
        sys.exit(1)
