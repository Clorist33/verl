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
"""EAGLE3 ``_postprocess`` patch (Megatron), mirroring ``mtp_patch.py``.

Under Megatron there is no central forward call -- the pipeline scheduler runs
microbatches, so hidden capture/use goes into ``GPTModel._postprocess`` just
like verl's MTP. This module patches ``_postprocess`` to, per microbatch:

1. compute the policy logits normally (unchanged policy path -> teacher);
2. pull the 3 aux hidden states captured in-flight (Eagle3HiddenCapture, already
   detached), feed the self-written draft, get per-step student logits;
3. compute ``L_draft`` (dense soft CE, loss_mcore) and **stash** it on the model.

Crucial difference from MTP: we do NOT call ``MTPLossAutoScaler`` -- the draft
gradient must not flow into the policy backbone. The stashed ``L_draft`` is
backward-ed separately by the engine with the draft's own optimizer (the draft
graph is rooted at the detached aux hidden, so it is independent of the policy
graph and survives the policy backward).
"""

import logging
import os
from typing import List, Optional

import torch

from verl.models.eagle3.loss_mcore import compute_draft_loss

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

try:
    from megatron.core.models.gpt.gpt_model import GPTModel
except ImportError:  # pragma: no cover
    GPTModel = None

try:
    from megatron.core.utils import unwrap_model
except ImportError:  # pragma: no cover
    try:
        from verl.utils.megatron_utils import unwrap_model
    except ImportError:
        unwrap_model = None


class _NeverRaised(Exception):
    """Placeholder exception used when torch has no OutOfMemoryError, so the except
    clause stays syntactically valid and can never match."""


# ---- OOM detection (shared by both draft exception handlers) ----
# torch.OutOfMemoryError exists from torch 2.x, and torch_npu's NPU OOM raises the same
# class (verified in a 2026-08-26 log: OutOfMemoryError('NPU out of memory. Tried to
# allocate ...')). Match on the exception type, never on "out of memory" in str(e):
# string matching depends on the error text and breaks on a torch upgrade or a backend
# switch -- one reason the earlier 82 silent failures went unnoticed for so long.
_OOM_ERRORS: tuple = tuple(
    e
    for e in (getattr(torch, "OutOfMemoryError", None), getattr(torch.cuda, "OutOfMemoryError", None))
    if isinstance(e, type) and issubclass(e, BaseException)
)
if not _OOM_ERRORS:  # pragma: no cover - fallback for very old torch; handled by the generic branch
    _OOM_ERRORS = (_NeverRaised,)


def _eagle3_empty_cache() -> None:
    """Release fragmented NPU/CUDA memory so OOM does not spill into the policy path.
    Never raises."""
    try:
        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as cache_err:
        logger.warning("eagle3_patch: empty_cache() failed: %r", cache_err)


def _eagle3_strict_draft() -> bool:
    """EAGLE3_STRICT_DRAFT=1 makes draft failures raise instead of being swallowed."""
    return os.getenv("EAGLE3_STRICT_DRAFT", "0") == "1"


def _get_patching_model(model: torch.nn.Module):
    """Unwrap to the GPTModel that owns ``_postprocess`` (mirrors mtp_patch)."""
    m = unwrap_model(model) if unwrap_model is not None else model
    if GPTModel is not None and isinstance(m, GPTModel):
        return m
    if hasattr(m, "language_model") and (GPTModel is None or isinstance(m.language_model, GPTModel)):
        return m.language_model
    if hasattr(m, "_postprocess"):
        return m
    logger.warning("eagle3_patch: %s is not a supported model for _postprocess patch", type(model).__name__)
    return None

# ======================================== draft forward entry point ========================================
def patch_eagle3_postprocess(
    model: torch.nn.Module,
    draft_module: torch.nn.Module,
    capture,
    ttt_length: int = 1,
    gamma: float = 0.8,
    temperature: float = 1.0,
):
    """Attach the draft/capture/config to the GPTModel and swap in the EAGLE3
    ``_postprocess``. Idempotent (re-patching updates the attached objects)."""

    # Unwrap to the policy's GPTModel.
    m = _get_patching_model(model)
    if m is None:
        return


    # Wrap the draft in a single-element list so nn.Module.__setattr__ does NOT
    # auto-register it as a submodule. If it were a submodule, its params would
    # leak into the policy's named_parameters()/state_dict(), and mbridge's
    # load_weights/save_weights walk would map the draft's `_eagle3_draft.*` keys
    # -> _weight_name_mapping_other does name.split(".")[2] -> IndexError. The
    # draft has its OWN load path (setup_eagle3_training) + optimizer + checkpoint,
    # so it must stay out of the policy submodule tree.
    m._eagle3_draft = [draft_module]
    m._eagle3_capture = capture                 # hidden capture handle
    m._eagle3_ttt_length = int(ttt_length)      # TTT length (default 1)
    m._eagle3_gamma = float(gamma)              # TTT time decay (0.8)
    m._eagle3_temperature = float(temperature)  # softmax temperature (1.0)
    if not hasattr(m, "_eagle3_draft_losses"):
        m._eagle3_draft_losses = []             # stash for the per-step draft losses
    if not hasattr(m, "_postprocess_backup_eagle3"):
        m._postprocess_backup_eagle3 = m._postprocess  # keep the original for unpatch

    # Point _postprocess at the EAGLE3 version: instead of only computing policy logits,
    # it also runs the draft forward and stashes the loss on every policy forward.
    m._postprocess = _megatron_gptmodel_postprocess_eagle3.__get__(m, m.__class__)

    # Bind the two routing branches onto the model instance.
    m._eagle3_collect_features_step = _eagle3_collect_features_step.__get__(m, m.__class__)
    m._eagle3_actor_only_step = _eagle3_actor_only_step.__get__(m, m.__class__)

    logger.warning("DRAFT-TRAIN: _postprocess hook registered on GPTModel, ttt_length=%d", ttt_length)


def unpatch_eagle3_postprocess(model: torch.nn.Module):
    """Restore the original ``_postprocess`` and drop every attached ``_eagle3_*``
    attribute. Used when training ends or the mode changes."""
    m = _get_patching_model(model)
    if m is None:
        return
    if hasattr(m, "_postprocess_backup_eagle3"):
        m._postprocess = m._postprocess_backup_eagle3
        del m._postprocess_backup_eagle3
    for attr in ("_eagle3_draft", "_eagle3_capture", "_eagle3_ttt_length",
                 "_eagle3_gamma", "_eagle3_temperature", "_eagle3_draft_losses",
                 "_eagle3_actor_only_step",
                 "_eagle3_collect_features_step", "_eagle3_collect_only", "_eagle3_feature_store",
                 "_eagle3_collect_config"):
        if hasattr(m, attr):
            delattr(m, attr)

# ======================================== draft-loss entry point ========================================
def stash_draft_loss(model: torch.nn.Module, loss: torch.Tensor) -> bool:
    """Stash one draft loss for ``drain_draft_losses`` to collect. Returns success.

    Pairs with :func:`drain_draft_losses` and resolves the owning module the same
    way, so a producer cannot stash onto a different object than the drain reads
    from. The in-forward path appends to ``self._eagle3_draft_losses`` directly --
    ``self`` is already the patched model, so it cannot get this wrong. Deferred
    training starts from the engine instead and reaches the model through
    ``_unwrap_gpt``, which resolves independently of ``_get_patching_model``;
    when the two disagree the loss is stashed where nobody drains it, the draft
    never backwards, and nothing raises.
    """
    m = _get_patching_model(model)
    if m is None:
        logger.error(
            "eagle3_patch: cannot stash draft loss -- %s did not resolve to a patched "
            "model, so the loss would be dropped and the draft would silently not train.",
            type(model).__name__,
        )
        return False
    if not hasattr(m, "_eagle3_draft_losses"):
        m._eagle3_draft_losses = []
    m._eagle3_draft_losses.append(loss)
    return True


def drain_draft_losses(model: torch.nn.Module) -> List[torch.Tensor]:
    """Pop all stashed per-microbatch draft losses (engine calls after forward)."""
    m = _get_patching_model(model)
    if m is None or not hasattr(m, "_eagle3_draft_losses"):
        return []
    losses = m._eagle3_draft_losses
    m._eagle3_draft_losses = []
    return losses


def peek_draft_losses(model: torch.nn.Module) -> List[torch.Tensor]:
    """Read stashed draft losses without clearing (for logging/inspection)."""
    m = _get_patching_model(model)
    if m is None or not hasattr(m, "_eagle3_draft_losses"):
        return []
    return list(m._eagle3_draft_losses)


def _eagle3_tp_world_size() -> int:
    """Tensor-model-parallel world size, or 1 if Megatron mpu is unavailable.

    EAGLE3's teacher logits must be the FULL policy vocab so ``t2d`` (length =
    full vocab) can select the draft's columns. Under TP>1 Megatron's
    ``output_layer`` (a vocab-parallel ColumnParallelLinear) returns only this
    rank's vocab shard unless we force a gather. So we detect TP>1 here and pass
    ``runtime_gather_output=True`` for the teacher logits computation.
    """
    try:
        from megatron.core import parallel_state as mpu

        return mpu.get_tensor_model_parallel_world_size()
    except Exception:
        return 1


def _megatron_gptmodel_postprocess_eagle3(
    self,
    hidden_states,
    input_ids,
    position_ids,
    labels,
    rotary_pos_emb,
    rotary_pos_cos,
    rotary_pos_sin,
    mtp_in_postprocess=None,
    loss_mask=None,
    decoder_input=None,
    attention_mask=None,
    padding_mask=None,
    inference_params=None,
    packed_seq_params=None,
    sequence_len_offset=None,
    runtime_gather_output=None,
    extra_block_kwargs=None,
    inference_context=None,
    output_processor=None,
    output_processor_context=None,
    is_spec_decode=None,
):
    """EAGLE3 postprocess: policy logits unchanged (teacher) + draft L_draft stash.

    Routing entry point, driven by two flags on the model instance.

    Three branches:
    1. ``_eagle3_collect_only`` -> stash the draft's training features on host and
       return the policy logits; the draft is NOT trained here;
    2. ``not _eagle3_enable_draft_training`` -> actor training step, policy logits only,
       draft untouched;
    3. otherwise -> policy logits plus an in-forward draft pass (forward + loss + stash).

    Branch 3 is unreachable in v3: the draft is trained by ``update_draft_deferred``
    after ``update_actor``, and the trainer sets ``enable_draft_training=False`` on every
    step (trainer_base ``_step_once`` step 4a). It is kept because it is the in-forward
    training path itself -- the code the deferred path reuses for forward + loss + stash.

    A missing ``_eagle3_enable_draft_training`` raises instead of defaulting: see the
    comment on the read below.
    """
    # Read the flag that transformer_impl.forward_step attached to the model instance.
    # It deliberately does NOT come from extra_block_kwargs: those are decoder-layer
    # kwargs, a dict that never carries these custom flags, so reading it there would
    # always miss and mode selection would fail silently.
    #
    # A missing attribute is a hard error, not a defaultable condition. forward_step
    # attaches it unconditionally (transformer_impl.py, function body top level) before
    # the model forward runs, and the patch itself is only installed when
    # enable_train=True -- so every forward that reaches here must have it. Defaulting
    # instead would pick a mode by guess: True silently runs a draft forward mid
    # actor-step (OOM), False silently skips draft training for the whole run. Both hide
    # the plumbing break that actually happened.
    if not hasattr(self, "_eagle3_enable_draft_training"):
        raise RuntimeError(
            "eagle3: _eagle3_enable_draft_training is missing on the model instance. "
            "transformer_impl.forward_step must attach it before every forward; reaching "
            "_postprocess without it means the flag plumbing is broken (the trainer's "
            "_eagle3_serial_flags never made it into the batch, or forward_step was "
            "bypassed). Refusing to guess a training mode."
        )
    enable_draft_training = self._eagle3_enable_draft_training

    if getattr(self, "_eagle3_collect_only", False):
        # Deferred training: collect features only. This runs on the compute_log_prob
        # forward (which PPO performs anyway); the draft is trained after update_actor
        # returns, using the hidden states stashed here.
        return self._eagle3_collect_features_step(
            hidden_states, input_ids, position_ids, loss_mask, runtime_gather_output
        )
    elif not enable_draft_training:
        # Actor training step: no draft involvement.
        return self._eagle3_actor_only_step(
            hidden_states, runtime_gather_output
        )
    # === Default path: policy logits, returned to the caller for the policy loss,
    # with the draft forward folded in when the gating below opens. ===
    output_weight = None
    if self.share_embeddings_and_output_weights:
        output_weight = self.shared_embedding_or_output_weight()

    if not self.post_process:
        # non-final PP stage: nothing to do for the draft here (PP=1 first version)
        return hidden_states

    # ---- policy logits (unchanged; policy return path keeps caller's gather) ----
    logits, _ = self.output_layer(hidden_states, weight=output_weight, runtime_gather_output=runtime_gather_output)
    logits = logits.transpose(0, 1).contiguous()  # [s b h] -> [b s h]

    # ---- draft path (training only, when we have labels/loss_mask) ----
    # _eagle3_draft is a single-element list (see patch_eagle3_postprocess) to keep
    # it out of the policy submodule registry; unwrap it here.
    _draft_holder = getattr(self, "_eagle3_draft", None)
    draft = _draft_holder[0] if _draft_holder else None
    capture = getattr(self, "_eagle3_capture", None)
    # Diagnostic: log the gate state once per forward-mode (train vs eval) so we can
    # tell whether the TRAINING forward opens the gate. The old one-shot burned during
    # the eval log_prob forward, hiding the training-forward state. Key by self.training.
    _gate_seen = getattr(self, "_eagle3_gate_logged_modes", None)
    if _gate_seen is None:
        _gate_seen = set()
        self._eagle3_gate_logged_modes = _gate_seen
    if bool(self.training) not in _gate_seen:
        _gate_seen.add(bool(self.training))
        logger.warning(
            "eagle3_patch: draft-gate check [training=%s] -> draft=%s capture=%s loss_mask=%s",
            bool(self.training), draft is not None, capture is not None, loss_mask is not None,
        )
    if draft is not None and capture is not None and self.training and loss_mask is not None:
        try:
            # Draft forward + loss + stash. This function only owns the failure policy
            # ("a draft failure must not take down policy training").
            _eagle3_draft_forward_and_stash_loss(
                self,
                hidden_states=hidden_states,
                input_ids=input_ids,
                position_ids=position_ids,
                loss_mask=loss_mask,
                output_weight=output_weight,
                logits=logits,
            )
        except _OOM_ERRORS as e:
            # OOM gets its own branch: it is the most common draft failure and must be
            # counted and surfaced at ERROR level. It is still swallowed (a draft failure
            # must not take down policy training), but never as a lone WARNING the way it
            # used to be -- on 2026-08-26 82 OOMs drowned in WARNINGs and a run where the
            # draft never trained went unnoticed.
            self._eagle3_draft_oom_count = getattr(self, "_eagle3_draft_oom_count", 0) + 1
            self._eagle3_draft_fail_count = getattr(self, "_eagle3_draft_fail_count", 0) + 1
            logger.error(
                "eagle3_patch: draft path OOM (rank cumulative %d; this microbatch's draft "
                "loss is discarded): %r",
                self._eagle3_draft_oom_count,
                e,
            )
            if self._eagle3_draft_oom_count in (1, 10, 100) or self._eagle3_draft_oom_count % 500 == 0:
                logger.error(
                    "eagle3_patch: %d draft OOMs so far. The draft is being skipped silently "
                    "and is barely training. Check (1) whether the actor step is failing to "
                    "disable draft (is enable_draft_training actually reaching forward_step?) "
                    "(2) whether the draft micro_batch_size is too large. "
                    "Set EAGLE3_STRICT_DRAFT=1 to let draft failures raise for diagnosis.",
                    self._eagle3_draft_oom_count,
                )
            _eagle3_empty_cache()
            if _eagle3_strict_draft():
                raise
        except Exception as e:
            # Non-OOM failures (shape mismatch, d2t/t2d out of range, ...) are almost
            # always real bugs and must not be downgraded to a WARNING.
            self._eagle3_draft_fail_count = getattr(self, "_eagle3_draft_fail_count", 0) + 1
            logger.error(
                "eagle3_patch: draft path raised (rank cumulative %d; this microbatch's draft "
                "loss is discarded): %r",
                self._eagle3_draft_fail_count,
                e,
            )
            if _eagle3_strict_draft():
                raise
        finally:
            # free captured tensors for the next microbatch (hooks stay registered)
            if capture is not None:
                capture.clear()

    return logits


def _eagle3_actor_only_step(self, hidden_states, runtime_gather_output):
    """Actor training step: policy logits only, draft disabled."""
    output_weight = None
    if self.share_embeddings_and_output_weights:
        output_weight = self.shared_embedding_or_output_weight()

    if not self.post_process:
        return hidden_states

    # Policy logits only.
    logits, _ = self.output_layer(hidden_states, weight=output_weight, runtime_gather_output=runtime_gather_output)
    if logits is not None:
        logits = logits.transpose(0, 1).contiguous()  # [s b v] -> [b s v]

    return logits


def _eagle3_draft_forward_and_stash_loss(
    self,
    hidden_states,
    input_ids,
    position_ids,
    loss_mask,
    output_weight,
    logits,
):
    """Draft forward + loss + stash: the single shared implementation.

    Extracted from the verified backup/before-serial-training version so the draft
    training logic has exactly one definition. The previous hand-copied duplicate had
    dropped the SP gather, got compute_draft_loss argument names and the ttt_length
    default wrong, and missed the loss_mask dimension handling -- three consecutive
    crashes from copy drift. One definition means a fix cannot be applied to only one
    of the callers.

    Callers own their own failure policy (one swallows failures to keep policy training
    alive; the other raises, because its only purpose is training the draft, so
    swallowing would waste the step and still report success) and capture.clear().

    Returns:
        The dict returned by compute_draft_loss (the loss has already been appended to
        ``self._eagle3_draft_losses``).
    """
    # aux hidden captured in-flight during the decoder forward (detached).
    # Under sequence_parallel (forced on when TP>1), the captured hidden is
    # SP-sharded on the sequence dim: (S/TP, B, H*num_aux). The draft
    # (MegatronEagle3DraftModel) is TP-sharded on the HIDDEN dim, not the sequence
    # dim, and its input_emb = embed_tokens(input_ids) is FULL sequence, so
    # cat(input_emb, hidden) needs full-seq aux too. Gather across the SP region
    # here (seqlen-first, gather dim 0), THEN transpose to (B, S, H*num_aux) as
    # draft.forward expects. aux is detached, so this gather never feeds gradient
    # back into the policy.
    capture = getattr(self, "_eagle3_capture", None)
    draft = self._eagle3_draft[0]

    aux_hidden = capture.get_captured(seqlen_first=True)  # (S/TP, B, H*num_aux)
    if getattr(self.config, "sequence_parallel", False) and _eagle3_tp_world_size() > 1:
        from megatron.core.tensor_parallel import gather_from_sequence_parallel_region

        aux_hidden = gather_from_sequence_parallel_region(aux_hidden)  # (S, B, H*num_aux)
    aux_hidden = aux_hidden.transpose(0, 1).contiguous()  # (B, S, H*num_aux)

    ttt_length = getattr(self, "_eagle3_ttt_length", 1)
    eagle_loss_mask = loss_mask
    if eagle_loss_mask.dim() == 1:
        eagle_loss_mask = eagle_loss_mask.unsqueeze(0)
    draft_input_ids = input_ids if input_ids.dim() == 2 else input_ids.unsqueeze(0)

    # ---- EAGLE alignment: the token is shifted one position left of the hidden ----
    # At inference (vllm-ascend llm_base_proposer.py:1434, "Shift the input ids by one
    # token") one draft step takes (f[p], x[p+1]): the hidden sits at p while the token
    # is the freshly sampled next one. Training must reproduce that offset, otherwise
    # the fusion the draft learns is misaligned by one position from how inference
    # feeds it. Measured on the initial ckpt: correct alignment gives loss 0.87 /
    # top1 79%, while no shift gives loss 9.28 / top1 6.9%.
    #
    # Row p's training sample = (f[p], x[p+1]) -> P(x[p+2]):
    #   input_ids shift left by one (the last row repeats itself; its teacher is
    #   suppressed by shift_teacher_left's valid[:,-1]=False, so it produces no loss);
    #   loss_mask shifts left by two to pick up the mask of the predicted token x[p+2]
    #   (same semantics as SpeCo base_trainer.py:2938's mask[2:2+L]), zero-padded at
    #   the tail.
    #
    # Known limitation: if one micro-batch packs several sequences into a single row
    # (THD packing), the shift bleeds across the sequence boundary into the start of
    # the next one. That matches the existing teacher left-shift in this function (each
    # sequence contaminates at most 1-2 rows, usually masked out by the prompt section
    # of loss_mask), and the current config (micro_batch_size_per_gpu=1, one sequence
    # per row) does not trigger it.
    draft_input_ids = torch.cat([draft_input_ids[:, 1:], draft_input_ids[:, -1:]], dim=1)
    eagle_loss_mask = torch.cat(
        [eagle_loss_mask[:, 2:], eagle_loss_mask.new_zeros(eagle_loss_mask.shape[0], 2)], dim=1
    )

    draft_out = draft(
        input_ids=draft_input_ids,
        hidden_states=aux_hidden,
        loss_mask=eagle_loss_mask,
        attention_mask=None,
        position_ids=position_ids,
        ttt_length=ttt_length,
    )

    # teacher = FULL-vocab policy logits so t2d (length = full vocab)
    # indexes correctly. Under TP=1 the policy `logits` above is already
    # full vocab. Under TP>1 it is only this rank's vocab shard, so
    # recompute the teacher from the same hidden with a gather. Extra
    # cost is training-only + draft-only; keeps the policy return path
    # (its own gather semantics) untouched.
    if _eagle3_tp_world_size() > 1:
        teacher_logits, _ = self.output_layer(
            hidden_states, weight=output_weight, runtime_gather_output=True
        )
        teacher_logits = teacher_logits.transpose(0, 1).contiguous()  # [s b v] -> [b s v]
    else:
        teacher_logits = logits

    # teacher detach happens inside the loss fn.
    t2d = draft.t2d
    logger.warning("-" * 50)
    logger.warning("DRAFT-TRAIN: hook triggered, captured hidden_states shape=%s, calling compute_draft_loss",
                   aux_hidden.shape if aux_hidden is not None else None)
    logger.warning("-" * 50)
    loss_out = compute_draft_loss(
        student_logits_per_step=draft_out["logits"],
        teacher_logits=teacher_logits,
        t2d=t2d,
        loss_mask=eagle_loss_mask,
        position_masks_per_step=draft_out.get("position_masks"),
        gamma=getattr(self, "_eagle3_gamma", 0.8),
        temperature=getattr(self, "_eagle3_temperature", 1.0),
    )
    if not hasattr(self, "_eagle3_draft_losses"):
        self._eagle3_draft_losses = []
    self._eagle3_draft_losses.append(loss_out["loss"])
    return loss_out


def lens_from_loss_mask(loss_mask: torch.Tensor):
    """Derive per-sample ``(prompt_len, response_len)`` from a ``(B, S)`` loss mask.

    The collect plan needs both, but neither is handed to ``_postprocess`` --
    only ``loss_mask``, which is True exactly on the response tokens the policy
    loss covers. That is enough: the first True is where the response starts, and
    the count of Trues is its length.

    ``prompt_len`` is returned as the first response position, so
    ``build_collect_plan``'s ``start = prompt_len - 1`` lands on the last prompt
    token -- the hidden that predicts response[0].

    Samples with an all-False row get ``(0, 0)`` and are dropped by the plan's
    length gate rather than producing a bogus window.

    Hole guard (same treatment as SpeCo): when ``loss_mask`` has False in the middle of
    a response (multi-turn / tool data), ``response_len`` equals the count of Trues and
    may be smaller than the actual span. This matches SpeCo, which also takes a
    continuous window and does not skip holes -- the difference is only in how precisely
    prompt_len/response_len are computed. A non-contiguous mask (True with False in
    between) logs a WARNING so multi-turn data is noticed, but it does not block (no
    impact for the current single-turn math data).
    """
    if loss_mask.dim() == 1:
        loss_mask = loss_mask.unsqueeze(0)
    mask = loss_mask.bool()
    response_lens = mask.sum(dim=1).to(torch.long)
    has_any = response_lens > 0
    # argmax on a bool row returns the first True; meaningless for all-False rows,
    # which has_any then zeroes out.
    first_true = mask.to(torch.uint8).argmax(dim=1).to(torch.long)
    prompt_lens = torch.where(has_any, first_true, torch.zeros_like(first_true))
    response_lens = torch.where(has_any, response_lens, torch.zeros_like(response_lens))

    # P2#5: detect non-contiguous mask (holes inside response) and warn.
    # A contiguous response has no False between the first True and the last True.
    # Check: count Trues between first and last True; if < (last - first + 1) there are holes.
    for b in range(mask.shape[0]):
        if not bool(has_any[b]):
            continue
        row = mask[b]
        last_true = int(row.flip(0).to(torch.uint8).argmax().item())
        last_true = int(mask.shape[1]) - 1 - last_true
        span = last_true - int(first_true[b].item()) + 1
        trues = int(response_lens[b].item())
        if trues < span:
            logger.warning(
                "[DRAFT-COLLECT] sample %d: non-contiguous loss_mask detected "
                "(span=%d, True count=%d, holes=%d). "
                "Window semantics may be off for multi-turn / tool data "
                "(SpeCo handles this the same way -- windows are contiguous).",
                b, span, trues, span - trues,
            )
            break  # warn once per postprocess call, not per sample

    return prompt_lens.cpu(), response_lens.cpu()


def _eagle3_collect_features_step(
    self,
    hidden_states,
    input_ids,
    position_ids,
    loss_mask,
    runtime_gather_output,
):
    """v3 deferred training: harvest draft features, train nothing here.

    Runs on the ``compute_log_prob`` forward, which PPO pays for anyway. The
    policy return path is byte-identical to the other branches -- the draft side
    only reads, and everything it reads is detached.

    Failures are swallowed with an ERROR, following the parallel path's stance:
    this branch rides a forward the policy needs, so breaking it would take down
    old_log_probs over a draft-side problem. A step that collects nothing is not
    silent either way -- ``train_draft_from_store`` warns on an empty store.
    """
    output_weight = None
    if self.share_embeddings_and_output_weights:
        output_weight = self.shared_embedding_or_output_weight()

    if not self.post_process:
        return hidden_states

    logits, _ = self.output_layer(hidden_states, weight=output_weight, runtime_gather_output=runtime_gather_output)
    logits = logits.transpose(0, 1).contiguous()  # [s b h] -> [b s h]

    store = getattr(self, "_eagle3_feature_store", None)
    capture = getattr(self, "_eagle3_capture", None)
    if store is None or capture is None or loss_mask is None:
        logger.warning(
            "eagle3_patch: collect-only step skipped (store=%s capture=%s loss_mask=%s)",
            store is not None, capture is not None, loss_mask is not None,
        )
        return logits

    try:
        from verl.models.eagle3.collect_plan import build_collect_plan
        from verl.models.eagle3.feature_store import collect_draft_features

        cfg = getattr(self, "_eagle3_collect_config", None) or {}
        # Quota is per STEP, not per micro-batch. _postprocess runs once per
        # micro-batch, so passing the configured quota straight through would
        # restart it on every call -- and at micro_batch_size_per_gpu=1 a quota
        # of 16 never binds on a batch of 1, so the step ends up collecting one
        # window per sequence. The budget object carries what is left.
        budget = getattr(self, "_eagle3_collect_budget", None)
        if budget is not None and budget.exhausted():
            return logits
        max_samples = budget.remaining_samples() if budget is not None else cfg.get("max_samples_per_replica", 16)
        max_tokens = budget.remaining_tokens() if budget is not None else cfg.get("max_tokens_per_replica", 16384)

        prompt_lens, response_lens = lens_from_loss_mask(loss_mask)
        plan = build_collect_plan(
            prompt_lens=prompt_lens,
            response_lens=response_lens,
            global_step=cfg.get("global_step", 0),
            window_train_rows=cfg.get("window_train_rows", 512),
            window_mode=cfg.get("window_mode", "front"),
            sample_rate=cfg.get("sample_rate", 1.0),
            max_samples_per_replica=max_samples,
            max_tokens_per_replica=max_tokens,
        )
        if plan is None:
            return logits

        # aux comes from the capture hooks (already detached); final_hidden is the
        # pre-lm_head activation this function was handed. Both are still
        # sequence-parallel sharded here -- collect_draft_features gathers them,
        # because the plan addresses global positions.
        stored = collect_draft_features(
            store=store,
            aux_hidden=capture.get_captured(seqlen_first=True),
            final_hidden=hidden_states,
            input_ids=input_ids,
            position_ids=position_ids,
            loss_mask=loss_mask,
            plan=plan,
            global_step=cfg.get("global_step", 0),
            sequence_parallel=getattr(self.config, "sequence_parallel", False),
            tp_world_size=_eagle3_tp_world_size(),
        )
        if budget is not None and stored:
            budget.consume(stored, stored * plan.hidden_rows)
        logger.debug(
            "[DRAFT-COLLECT] step %s: stashed %d/%d window(s) (%d candidates); "
            "step budget left: %s samples / %s rows",
            cfg.get("global_step", 0), stored, plan.selected_count, plan.candidate_count,
            budget.remaining_samples() if budget is not None else "n/a",
            budget.remaining_tokens() if budget is not None else "n/a",
        )
    except Exception as e:
        logger.error(
            "eagle3_patch: feature collection failed (%r). old_log_probs is unaffected; "
            "the draft simply has nothing to train on this step.",
            e, exc_info=True,
        )
        if _eagle3_strict_draft():
            raise
    finally:
        if capture is not None:
            capture.clear()

    return logits


