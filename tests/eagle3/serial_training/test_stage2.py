#!/usr/bin/env python3
'Test worker-level draft training interfaces.'

import pytest
import pytest
pytestmark = pytest.mark.skip(reason="asserts removed update_draft (3843cd6c merge)")

pytest.skip(
    "v1/v2 serial-training tests frozen: the APIs under test are commented out (P3-DEAD)",
    allow_module_level=True,
)

import sys
import inspect
from pathlib import Path

sys.path.insert(0, '/home/t00972278/verl')

def test_worker_classes():

    try:
        from verl.workers.engine_workers import TrainingWorker, ActorRolloutRefWorker

        return TrainingWorker, ActorRolloutRefWorker
    except Exception as e:

        sys.exit(1)

def test_update_draft_method(ActorRolloutRefWorker):

    if not hasattr(ActorRolloutRefWorker, 'update_draft'):

        sys.exit(1)

    method = getattr(ActorRolloutRefWorker, 'update_draft')
    sig = inspect.signature(method)
    params = list(sig.parameters.keys())

    expected_params = ['self', 'data']
    assert params == expected_params

def test_training_worker_methods(TrainingWorker):

    required_methods = [
        'train_batch',
        '_train_batch_original',
        '_train_batch_draft_only'
    ]

    for method_name in required_methods:
        if not hasattr(TrainingWorker, method_name):

            sys.exit(1)

        method = getattr(TrainingWorker, method_name)
        sig = inspect.signature(method)

def test_method_signatures(TrainingWorker):

    train_batch_sig = inspect.signature(TrainingWorker.train_batch)
    original_sig = inspect.signature(TrainingWorker._train_batch_original)
    draft_only_sig = inspect.signature(TrainingWorker._train_batch_draft_only)

    train_params = list(train_batch_sig.parameters.keys())
    original_params = list(original_sig.parameters.keys())
    draft_params = list(draft_only_sig.parameters.keys())

    expected = ['self', 'data']

    assert train_params == expected

    assert original_params == expected

    assert draft_params == expected

def test_method_docstrings(TrainingWorker):

    methods_to_check = [
        ('train_batch', 'routing'),
        ('_train_batch_original', 'original'),
        ('_train_batch_draft_only', 'Draft training'),
    ]

    for method_name, expected_keyword in methods_to_check:
        method = getattr(TrainingWorker, method_name)
        doc = method.__doc__

        assert doc and expected_keyword in doc

def main():

    TrainingWorker, ActorRolloutRefWorker = test_worker_classes()

    test_update_draft_method(ActorRolloutRefWorker)

    test_training_worker_methods(TrainingWorker)

    test_method_signatures(TrainingWorker)

    test_method_docstrings(TrainingWorker)

if __name__ == "__main__":
    main()
