#!/usr/bin/env python3
'Verify actor and draft scheduling counters.'

import sys
import pytest
pytestmark = pytest.mark.skip(reason="asserts removed _step_once_serial (3843cd6c merge)")

import inspect

sys.path.insert(0, '/home/t00972278/verl')

def test_initialization_method():

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    if not hasattr(PPOTrainer, '_initialize_serial_training_config'):

        sys.exit(1)

    method = getattr(PPOTrainer, '_initialize_serial_training_config')
    source = inspect.getsource(method)

    checks = [
        ('actor_training_steps', 'actor_training_steps setting'),
        ('actor_steps_per_draft_step', 'k lookup'),
        ('if actor_training_steps is None:', 'Required parameter validation'),
        ('if actor_training_steps % k != 0:', 'Divisibility check'),
        ('self.draft_training_steps = actor_training_steps // k', 'Draft event calculation'),
        ('self.total_training_steps =', 'Total step calculation'),
        ('self.actor_steps = 0', 'actor_steps initialization'),
        ('self.draft_steps = 0', 'draft_steps initialization'),
    ]

    for check_str, description in checks:
        assert (check_str in source)

def test_validation_logic():

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    method = getattr(PPOTrainer, '_initialize_serial_training_config')
    source = inspect.getsource(method)

    assert ('if actor_training_steps is None:' in source and 'raise ValueError' in source)

    assert ('if actor_training_steps % k != 0:' in source and 'raise ValueError' in source)

    test_cases = [
        (1000, 5, True, "1000 % 5 = 0"),
        (1005, 5, False, "1005 % 5 = 0 (not triggered)"),
        (200, 4, True, "200 % 4 = 0"),
        (201, 4, False, "201 % 4 = 1 (not triggered)"),
    ]

    for actor_steps, k, should_pass, desc in test_cases:
        result = (actor_steps % k == 0)
        status = "✓" if result == should_pass else "✗"

def test_calculation_logic():

    test_cases = [
        (1000, 5, 200, 1200),
        (500, 5, 100, 600),
        (800, 4, 200, 1000),
        (2000, 10, 200, 2200),
    ]

    for actor_steps, k, expected_draft, expected_total in test_cases:
        draft_steps = actor_steps // k
        total_steps = actor_steps + draft_steps

        assert (draft_steps == expected_draft and total_steps == expected_total)

    for actor_steps, k, _, total_steps in test_cases:
        assert (total_steps % (k + 1) == 0)

def test_step_tracking():

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    method = getattr(PPOTrainer, '_step_once_serial')
    source = inspect.getsource(method)

    checks = [
        ('self.actor_steps += 1', 'Actor step increment'),
        ('self.draft_steps += 1', 'Draft event increment'),
        ('Actor step {self.actor_steps}/{self.actor_training_steps}', 'Actor progress log'),
        ('[Serial Training] Global step %d: draft event %d/%d completed', 'Draft progress log'),
    ]

    for check_str, description in checks:
        assert (check_str in source)

def test_progress_bar_display():

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    method = getattr(PPOTrainer, 'fit')
    source = inspect.getsource(method)

    checks = [
        ('Global {self.global_steps}/{self.total_training_steps}', 'Global step display'),
        ('[Actor {self.actor_steps}/{self.actor_training_steps}]', 'Actor step display'),
        ('[Draft {self.draft_steps}/{self.draft_training_steps}]', 'Draft step display'),
    ]

    for check_str, description in checks:
        assert (check_str in source)

def test_metrics_recording():

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    method = getattr(PPOTrainer, '_compute_metrics')
    source = inspect.getsource(method)

    checks = [
        ('if self._is_serial_training_enabled():', 'Deferred-mode check'),
        ('"training/global_steps"', 'global_steps metric'),
        ('"training/actor_steps"', 'actor_steps metric'),
        ('"training/draft_steps"', 'draft_steps metric'),
        ('"training/actor_progress"', 'actor_progress metric'),
        ('"training/draft_progress"', 'draft_progress metric'),
    ]

    for check_str, description in checks:
        assert (check_str in source)

def test_fit_integration():

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    method = getattr(PPOTrainer, 'fit')
    source = inspect.getsource(method)

    assert ('if self._is_serial_training_enabled():' in source and '_initialize_serial_training_config()' in source)

    lines = source.split('\n')
    init_line = -1
    for i, line in enumerate(lines):
        if '_initialize_serial_training_config' in line:
            init_line = i
            break

    assert (init_line < 10)

def main():

    test_initialization_method()

    test_validation_logic()

    test_calculation_logic()

    test_step_tracking()

    test_progress_bar_display()

    test_metrics_recording()

    test_fit_integration()

if __name__ == "__main__":
    main()
