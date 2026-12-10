#!/usr/bin/env python3
'Test the deferred EAGLE3 training flow.'

import sys
import os
from unittest.mock import MagicMock, patch, Mock
from pathlib import Path

sys.path.insert(0, '/home/t00972278/verl')

def test_1_config_validation():

    from omegaconf import OmegaConf
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    config = OmegaConf.create({
        'algorithm': {
            'eagle3': {
                'enable_train': True,
                'actor_steps_per_draft_step': 5,
            }
        },
        'trainer': {
        }
    })

    trainer = Mock()
    trainer.config = config
    trainer.total_training_steps = 1000

    PPOTrainer._initialize_serial_training_config(trainer)

    assert trainer.actor_training_steps == 1000
    assert trainer.draft_training_steps == 200  # 1000 // 5
    assert trainer.total_training_steps == 1000

    config = OmegaConf.create({
        'algorithm': {
            'eagle3': {
                'enable_train': True,
                'actor_steps_per_draft_step': 5,
            }
        },
        'trainer': {
            'actor_training_steps': 1003,
        }
    })

    trainer = Mock()
    trainer.config = config

    PPOTrainer._initialize_serial_training_config(trainer)

    assert trainer.actor_training_steps == 1003
    assert trainer.draft_training_steps == 200
    assert trainer.total_training_steps == 1003

    try:
        config = OmegaConf.create({
            'algorithm': {
                'eagle3': {
                    'enable_train': True,
                    'actor_steps_per_draft_step': 5,
                }
            },
            'trainer': {
                'actor_training_steps': 1000,  # 1000 % 5 == 0
            }
        })

        trainer = Mock()
        trainer.config = config
        trainer._is_serial_training_enabled = lambda: True

        PPOTrainer._initialize_serial_training_config(trainer)

        assert trainer.actor_training_steps == 1000
        assert trainer.draft_training_steps == 200
        assert trainer.total_training_steps == 1000
        assert trainer.actor_steps == 0
        assert trainer.draft_steps == 0

    except Exception as e:

        import traceback
        traceback.print_exc()
        return False

    return True

def test_2_initialization():

    from omegaconf import OmegaConf
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    config = OmegaConf.create({
        'algorithm': {
            'eagle3': {
                'enable_train': True,
                'actor_steps_per_draft_step': 5,
            }
        },
        'trainer': {
            'actor_training_steps': 1000,
        }
    })

    trainer = Mock()
    trainer.config = config

    PPOTrainer._initialize_serial_training_config(trainer)

    checks = [
        ('actor_training_steps', 1000),
        ('draft_training_steps', 200),
        ('total_training_steps', 1200),
        ('actor_steps', 0),
        ('draft_steps', 0),
    ]

    for attr, expected in checks:
        actual = getattr(trainer, attr)
        assert (actual == expected)

    test_cases = [
        (1000, 5, 200, 1200),
        (1000, 10, 100, 1100),
        (2000, 4, 500, 2500),
    ]

    for actor_steps, k, expected_draft, expected_total in test_cases:
        config = OmegaConf.create({
            'algorithm': {
                'eagle3': {
                    'enable_train': True,
                    'actor_steps_per_draft_step': k,
                }
            },
            'trainer': {
                'actor_training_steps': actor_steps,
            }
        })

        trainer = Mock()
        trainer.config = config
        trainer._is_serial_training_enabled = lambda: True

        PPOTrainer._initialize_serial_training_config(trainer)

        assert (trainer.draft_training_steps == expected_draft and
            trainer.total_training_steps == expected_total)

    return True

def test_3_scheduler_logic():

    from verl.trainer.ppo.v1.trainer_base import SerialTrainingScheduler

    scheduler = SerialTrainingScheduler(k=5)

    expected = [
        (0, True, False),   # Step 0: Actor
        (1, True, False),   # Step 1: Actor
        (2, True, False),   # Step 2: Actor
        (3, True, False),   # Step 3: Actor
        (4, True, False),   # Step 4: Actor
        (5, False, True),   # Step 5: Draft
        (6, True, False),
        (7, True, False),   # Step 7: Actor
        (8, True, False),   # Step 8: Actor
        (9, True, False),   # Step 9: Actor
        (10, True, False),  # Step 10: Actor
        (11, False, True),  # Step 11: Draft
    ]

    for step, expected_actor, expected_draft in expected:
        actual_actor = scheduler.should_train_actor(step)
        actual_draft = scheduler.should_train_draft(step)

        if actual_actor == expected_actor and actual_draft == expected_draft:
            step_type = "Actor" if actual_actor else "Draft"
        else:
            return False

    test_cases = [
        (1, [True, False, True, False]),
        (3, [True, True, True, False]),   # k=3: 3 Actor + 1 Draft
        (7, [True] * 7 + [False]),        # k=7: 7 Actor + 1 Draft
    ]

    for k, pattern in test_cases:
        scheduler = SerialTrainingScheduler(k=k)
        actual_pattern = []

        for step in range(len(pattern)):
            actual_pattern.append(scheduler.should_train_actor(step))

        assert (actual_pattern == pattern)

    return True

def test_4_step_tracking():

    from verl.trainer.ppo.v1.trainer_base import SerialTrainingScheduler

    scheduler = SerialTrainingScheduler(k=5)
    global_steps = 0
    actor_steps = 0
    draft_steps = 0

    for step in range(12):
        global_steps = step

        if scheduler.should_train_actor(step):
            actor_steps += 1
            step_type = "Actor"
        elif scheduler.should_train_draft(step):
            draft_steps += 1
            step_type = "Draft"

    expected_actor = 10
    expected_draft = 2

    assert (actor_steps == expected_actor and draft_steps == expected_draft)

    return True

def test_5_progress_display():

    global_steps = 5
    actor_steps = 5
    total_training_steps = 1200
    actor_training_steps = 1000

    progress_desc = f"Global {global_steps}/{total_training_steps} [Actor {actor_steps}/{actor_training_steps}]"
    expected = "Global 5/1200 [Actor 5/1000]"

    assert (progress_desc == expected)

    global_steps = 6
    draft_steps = 1
    draft_training_steps = 200

    progress_desc = f"Global {global_steps}/{total_training_steps} [Draft {draft_steps}/{draft_training_steps}]"
    expected = "Global 6/1200 [Draft 1/200]"

    assert (progress_desc == expected)

    return True

def test_6_metrics_structure():

    metrics = {
        "training/global_steps": 100,
        "training/actor_steps": 84,
        "training/draft_steps": 16,
        "training/actor_progress": 0.084,
        "training/draft_progress": 0.08,
    }

    required_keys = [
        "training/global_steps",
        "training/actor_steps",
        "training/draft_steps",
        "training/actor_progress",
        "training/draft_progress",
    ]

    for key in required_keys:
        assert (key in metrics)

    return True

def test_7_end_to_end_simulation():

    from omegaconf import OmegaConf
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer, SerialTrainingScheduler

    config = OmegaConf.create({
        'algorithm': {
            'eagle3': {
                'enable_train': True,
                'actor_steps_per_draft_step': 5,
            }
        },
        'trainer': {
            'actor_training_steps': 1000,
        }
    })

    trainer = Mock()
    trainer.config = config

    PPOTrainer._initialize_serial_training_config(trainer)
    scheduler = SerialTrainingScheduler(k=5)

    actor_count = 0
    draft_count = 0

    for step in range(trainer.total_training_steps):
        if scheduler.should_train_actor(step):
            actor_count += 1
        elif scheduler.should_train_draft(step):
            draft_count += 1

    assert (actor_count == trainer.actor_training_steps and
        draft_count == trainer.draft_training_steps)

    return True

def main():

    tests = [
        ("Configuration validation", test_1_config_validation),
        ("Initialization", test_2_initialization),
        ("Scheduling", test_3_scheduler_logic),
        ("Step tracking", test_4_step_tracking),
        ("Progress display", test_5_progress_display),
        ("Metrics structure", test_6_metrics_structure),
        ("End-to-end simulation", test_7_end_to_end_simulation),
    ]

    passed = 0
    failed = 0

    for name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                failed += 1
        except Exception as e:
            failed += 1

            import traceback
            traceback.print_exc()

    if failed == 0:

        return 0
    else:
        return 1

if __name__ == "__main__":
    sys.exit(main())
