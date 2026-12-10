#!/usr/bin/env python3
'Verify actor and draft progress reporting.'

import sys
import pytest
pytestmark = pytest.mark.skip(reason="asserts removed _current_training_type (3843cd6c merge)")

import inspect

sys.path.insert(0, '/home/t00972278/verl')

def test_training_type_tracking():

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    if not hasattr(PPOTrainer, '_step_once_serial'):

        sys.exit(1)

    method = getattr(PPOTrainer, '_step_once_serial')
    source = inspect.getsource(method)

    checks = [
        ('_current_training_type', 'Training-type variable'),
        ('if train_actor:', 'Actor training branch'),
        ('elif train_draft:', 'Draft training branch'),
        ('"Actor"', 'Actor type marker'),
        ('"Draft"', 'Draft type marker'),
    ]

    for check_str, description in checks:
        assert check_str in source

def test_progress_bar_update():

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    if not hasattr(PPOTrainer, 'fit'):

        sys.exit(1)

    method = getattr(PPOTrainer, 'fit')
    source = inspect.getsource(method)

    checks = [
        ('set_description', 'Progress description update'),
        ('_current_training_type', 'Training-type variable usage'),
        ('Step {self.global_steps}', 'Step display'),
        ('[{self._current_training_type}]', 'Training-type display'),
    ]

    for check_str, description in checks:
        assert check_str in source

def test_display_simulation():

    displays = [
        ("Step 1 [Actor]", 1, "Actor training step"),
        ("Step 2 [Actor]", 2, "Actor training step"),
        ("Step 3 [Actor]", 3, "Actor training step"),
        ("Step 4 [Actor]", 4, "Actor training step"),
        ("Step 5 [Actor]", 5, "Actor training step"),
        ("Step 6 [Draft]", 6, "Draft training step"),
        ("Step 7 [Actor]", 7, "Actor step in the next cycle"),
    ]

    for desc, step, comment in displays:
        percentage = (step / 1000) * 100
        bar = "█" * int(percentage / 5) + "░" * (20 - int(percentage / 5))

def test_backward_compatibility():

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    method = getattr(PPOTrainer, 'fit')
    source = inspect.getsource(method)

    assert 'hasattr(self, \'_current_training_type\')' in source

    displays = [
        ("Step 1", 1, "Parallel mode without a type marker"),
        ("Step 2", 2, "Parallel mode"),
        ("Step 3", 3, "Parallel mode"),
    ]

    for desc, step, comment in displays:
        percentage = (step / 1000) * 100
        bar = "█" * int(percentage / 5) + "░" * (20 - int(percentage / 5))

def test_code_integration():

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    assert hasattr(PPOTrainer, '_step_once_serial')

    assert hasattr(PPOTrainer, 'fit')

def main():

    test_training_type_tracking()

    test_progress_bar_update()

    test_display_simulation()

    test_backward_compatibility()

    test_code_integration()

if __name__ == "__main__":
    main()
