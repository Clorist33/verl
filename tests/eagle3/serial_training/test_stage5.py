#!/usr/bin/env python3
'Test EAGLE3 engine integration.'

import pytest
pytestmark = pytest.mark.skip(reason="v3 removed train_draft_only flag; postprocess_routing.py replaces stage3/4/5")

import sys
import inspect
from pathlib import Path

sys.path.insert(0, '/home/t00972278/verl')

def test_import_module():

    try:
        from verl.workers.engine.megatron import transformer_impl

        return transformer_impl
    except Exception as e:

        import traceback
        traceback.print_exc()
        sys.exit(1)

def test_class_exists(transformer_impl):

    if not hasattr(transformer_impl, 'MegatronEngineWithLMHead'):

        sys.exit(1)

    return transformer_impl.MegatronEngineWithLMHead

def test_method_exists(MegatronEngineWithLMHead):

    if not hasattr(MegatronEngineWithLMHead, 'postprocess_micro_batch_func'):

        sys.exit(1)

def test_method_signature(MegatronEngineWithLMHead):

    method = getattr(MegatronEngineWithLMHead, 'postprocess_micro_batch_func')
    sig = inspect.signature(method)
    params = list(sig.parameters.keys())

    expected_params = ['self', 'output', 'data', 'forward_only', 'loss_function']
    assert (params[:5] == expected_params)

def test_loss_aggregation_logic(MegatronEngineWithLMHead):

    method = getattr(MegatronEngineWithLMHead, 'postprocess_micro_batch_func')
    source = inspect.getsource(method)

    checks = [
        ('train_draft_only', 'Read the train_draft_only flag'),
        ('if train_draft_only:', 'Draft training branch'),
        ('draft_losses', 'Draft losses variable'),
        ('_eagle3_draft_losses', 'Read stashed draft losses'),
        ('torch.stack(draft_losses).mean()', 'Aggregate draft loss'),
        ('draft/loss', 'Draft loss metrics'),
        ('draft/num_microbatches', 'Draft microbatch count metric'),
    ]

    for check_str, description in checks:
        assert (check_str in source)

def test_flag_reading_mechanism(MegatronEngineWithLMHead):

    method = getattr(MegatronEngineWithLMHead, 'postprocess_micro_batch_func')
    source = inspect.getsource(method)

    assert ('data.extra_info.get("train_draft_only"' in source)

    assert ('False)' in source or ', False)' in source)

def test_branch_logic(MegatronEngineWithLMHead):

    method = getattr(MegatronEngineWithLMHead, 'postprocess_micro_batch_func')
    source = inspect.getsource(method)

    if 'if train_draft_only:' in source:

        draft_branch_checks = [
            ('draft_losses = []', 'Initialize the draft loss list'),
            ('for module in self.model:', 'Iterate over model modules'),
            ('module._eagle3_draft_losses', 'Read stashed losses'),
            ('.clear()', 'Clear stashed losses'),
        ]

        for check_str, desc in draft_branch_checks:
            assert (check_str in source)
    else:
        raise AssertionError("Draft loss branch is missing")

    assert ('else:' in source and 'loss_function(model_output=model_output' in source)

def test_metrics_structure(MegatronEngineWithLMHead):

    method = getattr(MegatronEngineWithLMHead, 'postprocess_micro_batch_func')
    source = inspect.getsource(method)

    # Draft metrics
    assert ('"draft/loss"' in source)

    assert ('"draft/num_microbatches"' in source)

    assert ('if draft_losses:' in source or 'if len(draft_losses)' in source)

def main():

    transformer_impl = test_import_module()

    MegatronEngineWithLMHead = test_class_exists(transformer_impl)

    test_method_exists(MegatronEngineWithLMHead)

    test_method_signature(MegatronEngineWithLMHead)

    test_loss_aggregation_logic(MegatronEngineWithLMHead)

    test_flag_reading_mechanism(MegatronEngineWithLMHead)

    test_branch_logic(MegatronEngineWithLMHead)

    test_metrics_structure(MegatronEngineWithLMHead)

if __name__ == "__main__":
    main()
