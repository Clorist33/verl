# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
"""Regression: enable_draft_training=False must be set on EVERY step, not only draft steps.

The draft is never trained inside the policy forward -- v3 trains it in
update_draft_deferred, after update_actor. So _step_once must set
``_eagle3_serial_flags = {'enable_draft_training': False}`` unconditionally.

The bug this pins: the assignment used to live inside ``if train_draft:``. On a
non-draft step the attribute did not exist, ``_update_actor``'s ``hasattr`` guard
skipped the re-injection, and worker-side ``forward_step`` fell back to its default
``enable_draft_training=True`` (transformer_impl.py). ``_postprocess`` then took the
in-forward draft branch during an actor step -- the OOM the re-injection comment warns
about.

k=1 hid it (every step is a draft step). k=5 hit it on steps 1-4, i.e. until the first
draft step finally created the attribute.

Run with pytest:
  python3 -m pytest tests/eagle3/serial_training/test_draft_flag_always_injected.py -q
"""

import ast
import inspect
import textwrap

from verl.trainer.ppo.v1.trainer_base import PPOTrainer


def _assign_depth(func, target_attr: str) -> int:
    """Return how deeply the assignment to ``self.<target_attr>`` is nested.

    0 == directly in the function body (unconditional). >0 == inside if/for/with.
    Walks the AST rather than matching indentation so reformatting cannot fool it.
    """
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    fn = tree.body[0]

    def walk(stmts, depth):
        for st in stmts:
            if isinstance(st, ast.Assign):
                for t in st.targets:
                    if (
                        isinstance(t, ast.Attribute)
                        and t.attr == target_attr
                        and isinstance(t.value, ast.Name)
                        and t.value.id == "self"
                    ):
                        return depth
            for field in ("body", "orelse", "finalbody"):
                inner = getattr(st, field, None)
                if isinstance(inner, list):
                    found = walk(inner, depth + 1)
                    if found is not None:
                        return found
        return None

    found = walk(fn.body, 0)
    assert found is not None, f"self.{target_attr} is never assigned in {func.__name__}"
    return found


def test_serial_flags_are_assigned_unconditionally():
    """The flag dict must be built in _step_once's body, not under `if train_draft`."""
    depth = _assign_depth(PPOTrainer._step_once, "_eagle3_serial_flags")
    assert depth == 0, (
        "_eagle3_serial_flags is assigned inside a conditional (nesting depth "
        f"{depth}). On a non-draft step the attribute would not exist, _update_actor's "
        "hasattr guard would skip re-injection, and worker forward_step would default to "
        "enable_draft_training=True -- running a draft forward during an actor step."
    )


def test_flag_value_disables_in_forward_draft_training():
    """Whatever the nesting, the value handed to the worker must disable in-forward draft."""
    src = inspect.getsource(PPOTrainer._step_once)
    assert "'enable_draft_training': False" in src or '"enable_draft_training": False' in src, (
        "_step_once no longer sets enable_draft_training=False; v3 trains the draft in "
        "update_draft_deferred, so the in-forward path must stay off."
    )


def test_collect_gate_stays_conditional():
    """eagle3_collect_only must remain gated on train_draft -- it is the per-k switch."""
    depth = _assign_depth(PPOTrainer._step_once, "_eagle3_collect_this_step")
    assert depth > 0, (
        "_eagle3_collect_this_step became unconditional; feature collection would then "
        "run on every step instead of every k-th step."
    )


def test_update_actor_reinjects_the_flags():
    """_update_actor must re-inject, because kv_batch_put rebuilds extra_info."""
    src = inspect.getsource(PPOTrainer._update_actor)
    assert "_eagle3_serial_flags" in src, (
        "_update_actor no longer re-injects _eagle3_serial_flags. extra_info is rebuilt by "
        "_compute_old_log_prob's kv_batch_put, so without this the worker sees no flag."
    )
