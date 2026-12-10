# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
'Verify context-parallel guards and sequence-parallel support.'

import sys
import types
from contextlib import contextmanager

class _FakeConfig:
    """Stand-in for gpt.config carrying only the sequence_parallel flag."""

    def __init__(self, sequence_parallel):
        self.sequence_parallel = sequence_parallel

class _FakeGPT:
    def __init__(self, sequence_parallel):
        self.config = _FakeConfig(sequence_parallel)

@contextmanager
def _mock_parallel_state(cp_size, tp_size):

    import megatron.core as mcore

    real_ps = getattr(mcore, "parallel_state", None)
    fake_ps = types.SimpleNamespace(
        get_context_parallel_world_size=lambda: cp_size,
        get_tensor_model_parallel_world_size=lambda: tp_size,
    )
    mcore.parallel_state = fake_ps
    sys.modules["megatron.core.parallel_state"] = fake_ps
    try:
        yield
    finally:
        if real_ps is not None:
            mcore.parallel_state = real_ps
            sys.modules["megatron.core.parallel_state"] = real_ps

def _run_case(name, sp, cp, tp, expect_raise):
    from verl.models.eagle3.engine_support import _assert_no_sp_cp

    gpt = _FakeGPT(sequence_parallel=sp)
    raised = None
    with _mock_parallel_state(cp_size=cp, tp_size=tp):
        try:
            _assert_no_sp_cp(gpt)
        except ValueError as e:
            raised = e

    ok = (raised is not None) == expect_raise
    status = "PASS" if ok else "FAIL"
    detail = f"raised={raised!r}" if raised is not None else "no raise"
    if not ok:
        raise AssertionError(
            f"{name}: expected {'raise' if expect_raise else 'no raise'} "
            f"for SP={sp} CP={cp} TP={tp}, got {detail}"
        )
    # Extra: when CP>1 raises, the message must mention context parallelism, not SP.
    if raised is not None:
        msg = str(raised)
        assert "context parallel" in msg.lower(), f"{name}: raise msg should cite CP, got: {msg}"
        assert "sequence_parallel=True" not in msg, (
            f"{name}: raise msg must NOT forbid SP anymore, got: {msg}"
        )
    return ok

def main():
    # (name, sp, cp, tp, expect_raise)
    cases = [
        # SP now allowed at TP>1 (the whole point of the change) -> NO raise
        ("SP=True,  CP=1, TP=4  (MoE+TP normal case)", True, 1, 4, False),
        # SP off, CP=1 -> NO raise (still fine)
        ("SP=False, CP=1, TP=4", False, 1, 4, False),
        # SP off, TP=1 -> NO raise
        ("SP=False, CP=1, TP=1", False, 1, 1, False),
        # CP>1 still forbidden regardless of SP
        ("SP=True,  CP=2, TP=4  (CP must still fail)", True, 2, 4, True),
        ("SP=False, CP=2, TP=4  (CP must still fail)", False, 2, 4, True),
    ]
    all_ok = True
    for name, sp, cp, tp, expect_raise in cases:
        try:
            _run_case(name, sp, cp, tp, expect_raise)
        except AssertionError as e:
            all_ok = False

    if all_ok:
        return 0
    return 1

if __name__ == "__main__":
    sys.exit(main())
