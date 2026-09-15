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
"""EAGLE3 online draft-model training (Megatron backend).

The draft is ``MegatronEagle3DraftModel`` (``draft_megatron.py``): a MegatronModule
whose TransformerBlock is TP-sharded like the policy. No modelopt dependency.
See the EAGLE3 design docs (development notes / verl_eagle3.md).

Deliberately no eager model imports here: ``draft_megatron`` needs ``megatron.core``,
and importing it from this ``__init__`` would make ``import verl.models.eagle3`` a
hard Megatron dependency. All call sites use submodule imports, e.g.
``from verl.models.eagle3.draft_megatron import MegatronEagle3DraftModel``.
"""
