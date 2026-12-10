#!/usr/bin/env python3
'Actor and draft batch configuration tests.'

import pytest
import pytest
pytestmark = pytest.mark.skip(reason="asserts removed update_draft (3843cd6c merge)")

pytest.skip(
    "v1/v2 serial-training tests frozen: the APIs under test are commented out (P3-DEAD)",
    allow_module_level=True,
)

import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, '/home/t00972278/verl')

def test_actor_config_draft_fields():

    from verl.workers.config import ActorConfig
    import inspect

    if hasattr(ActorConfig, '__annotations__'):
        annotations = ActorConfig.__annotations__
    else:
        source = inspect.getsource(ActorConfig)
        annotations = {}

    draft_fields = [
        'draft_ppo_mini_batch_size',
        'draft_ppo_micro_batch_size',
        'draft_ppo_micro_batch_size_per_gpu',
        'draft_ppo_infer_micro_batch_size_per_gpu',
    ]

    source = inspect.getsource(ActorConfig)

    for field in draft_fields:
        assert field in source

def test_fallback_mechanism():

    from verl.workers.config import ActorConfig
    import inspect

    source = inspect.getsource(ActorConfig)

    draft_params = [
        'draft_ppo_mini_batch_size',
        'draft_ppo_micro_batch_size_per_gpu',
    ]

    for param in draft_params:
        for line in source.split('\n'):
            if param in line and ':' in line:
                if 'None' in line or 'Optional' in line:

                    break
        else:
            raise AssertionError(f"Draft parameter {param} must be optional or default to None")

def test_apply_draft_batch_config_logic():

    import inspect
    from verl.workers.engine_workers import ActorRolloutRefWorker

    if not hasattr(ActorRolloutRefWorker, '_apply_draft_batch_config'):

        sys.exit(1)

    method = getattr(ActorRolloutRefWorker, '_apply_draft_batch_config')
    source = inspect.getsource(method)

    checks = [
        ('draft_ppo_mini_batch_size', 'Draft mini-batch size'),
        ('draft_ppo_micro_batch_size', 'Draft micro-batch size'),
        ('draft_ppo_micro_batch_size_per_gpu', 'Draft micro batch size per GPU'),
        ('getattr(config,', 'Read configuration with getattr'),
        ('if draft_mini_bsz is not None:', 'Fallback condition'),
        ('tu.assign_non_tensor_data', 'Apply configuration to data'),
    ]

    for check_str, description in checks:
        assert check_str in source

def test_update_draft_integration():

    import inspect
    from verl.workers.engine_workers import ActorRolloutRefWorker

    method = getattr(ActorRolloutRefWorker, 'update_draft')
    source = inspect.getsource(method)

    assert '_apply_draft_batch_config' in source

    lines = source.split('\n')
    apply_line = -1
    flag_line = -1

    for i, line in enumerate(lines):
        if '_apply_draft_batch_config' in line:
            apply_line = i
        if 'train_draft_only' in line:
            flag_line = i

    assert apply_line < flag_line

def test_backward_compatibility():

    from verl.workers.config import ActorConfig
    import inspect

    source = inspect.getsource(ActorConfig)

    assert 'draft_ppo_mini_batch_size: Optional[int] = None' in source

    assert 'draft_ppo_micro_batch_size_per_gpu: Optional[int] = None' in source

def main():

    test_actor_config_draft_fields()

    test_fallback_mechanism()

    test_apply_draft_batch_config_logic()

    test_update_draft_integration()

    test_backward_compatibility()

if __name__ == "__main__":
    main()
