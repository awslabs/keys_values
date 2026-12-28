# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Rollouts of a GRPO group on several GPUs.

The rollouts of a group are independent of each other, and with exact
attention each one holds a KV cache as long as prompt plus completion. A group
that does not fit on the training GPU can be split:

- over GPUs: :class:`RolloutWorkers` starts one process per extra GPU. Each
  holds a copy of the policy and generates its share of the group, in
  parallel with the training GPU. The gradient pass stays on the training
  GPU.
- in time: a GPU generates its share in sub-batches (``micro_batch``), one
  after the other.

Weights reach the workers through a file that the trainer rewrites after
every optimizer step (:meth:`RolloutWorkers.sync_weights`). A worker sees one
GPU only (``CUDA_VISIBLE_DEVICES``), so the code it runs is the single-GPU
code. :func:`split_rollout_fn` returns the function to pass to
:func:`keys_values.rl.grpo.loop.grpo_step` as ``rollout_fn``.
"""

from __future__ import annotations

import os
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from keys_values.rl.grpo.rollout import generate_completions_with_logprobs

Rollouts = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def parse_rollout_split(text: str, total: int) -> List[int]:
    """Rollouts per GPU from a string like ``"2,3,3"``: the first entry is
    the training GPU's share (0 is allowed), the others are the shares of
    the worker GPUs. The shares must sum to `total`."""
    try:
        split = [int(x) for x in text.split(",")]
    except ValueError:
        raise ValueError(f"rollout split {text!r}: expected integers like '4,4'")
    if any(s < 0 for s in split) or any(s == 0 for s in split[1:]):
        raise ValueError(
            f"rollout split {text!r}: shares must be >= 0 for the training GPU "
            "(first entry) and >= 1 for the others"
        )
    if sum(split) != total:
        raise ValueError(f"rollout split {text!r} sums to {sum(split)}, not {total}")
    return split


def merge_rollouts(parts: Sequence[Rollouts], pad_token_id: int) -> Rollouts:
    """Concatenate rollouts generated in several batches along the batch
    dimension. A batch stops when its last row has stopped, so batches differ
    in length: shorter ones are padded on the right (``pad_token_id``,
    log-prob 0, mask 0), as rows that stop early are within a batch."""
    width = max(p[0].shape[1] for p in parts)
    completions, logps, masks = [], [], []
    for comp, logp, mask in parts:
        extra = width - comp.shape[1]
        if extra > 0:
            comp = torch.nn.functional.pad(comp, (0, extra), value=pad_token_id)
            logp = torch.nn.functional.pad(logp, (0, extra), value=0.0)
            mask = torch.nn.functional.pad(mask, (0, extra), value=0.0)
        completions.append(comp)
        logps.append(logp)
        masks.append(mask)
    return torch.cat(completions), torch.cat(logps), torch.cat(masks)


def generate_rollouts(
    gpt_model,
    inference,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    micro_batch: Optional[int] = None,
    pad_token_id: int = 0,
    **sample_kwargs,
) -> Rollouts:
    """Completions, sampling log-probs and mask for the rows of `prompt_ids`
    (see :func:`generate_completions_with_logprobs`), generated in
    sub-batches of at most `micro_batch` rows (``None``: one batch)."""
    num = prompt_ids.shape[0]
    size = num if not micro_batch else min(micro_batch, num)
    gpt_model.eval()
    gpt_model.set_max_seq_length(prompt_ids.shape[1] + max_new_tokens)
    parts = [
        generate_completions_with_logprobs(
            inference=inference,
            prompt_ids=prompt_ids[start : start + size],
            max_new_tokens=max_new_tokens,
            pad_token_id=pad_token_id,
            **sample_kwargs,
        )
        for start in range(0, num, size)
    ]
    return parts[0] if len(parts) == 1 else merge_rollouts(parts, pad_token_id)


def worker_seed(seed: int, worker: int) -> int:
    """Seed of worker `worker` for a group whose seed is `seed`. Workers
    must not share a seed: they sample for the same prompt with the same
    weights, so equal seeds would give equal completions."""
    return (seed * 1009 + 1 + worker) % (2**63 - 1)


def _device_info(device: torch.device) -> str:
    if device.type != "cuda":
        return str(device)
    free, total = torch.cuda.mem_get_info(device)
    return (
        f"GPU {os.environ.get('CUDA_VISIBLE_DEVICES')} "
        f"({torch.cuda.get_device_name(device)}, {free / 2**30:.0f} of "
        f"{total / 2**30:.0f} GiB free with the policy loaded)"
    )


def _worker_main(conn, build_fn, build_kwargs) -> None:
    """Loop of a rollout worker process. Messages are ``(kind, payload)``
    pairs; tensors travel as numpy arrays. The process was started with
    ``CUDA_VISIBLE_DEVICES`` naming its GPU."""
    try:
        gpt_model, inference = build_fn(**build_kwargs)
        device = next(gpt_model.parameters()).device
        if device.type == "cuda" and torch.cuda.device_count() != 1:
            raise RuntimeError(
                f"rollout worker sees {torch.cuda.device_count()} GPUs "
                f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}), "
                "expected its own one"
            )
        conn.send(("ready", _device_info(device)))
        while True:
            kind, payload = conn.recv()
            if kind == "stop":
                break
            if kind == "weights":
                state = torch.load(
                    payload["path"], map_location=device, weights_only=True
                )
                gpt_model.load_state_dict(state, strict=True)
                del state
                if payload["reset_inference"]:
                    inference.reset()
                conn.send(("synced", None))
            elif kind == "generate":
                torch.manual_seed(payload["seed"])
                prompt_ids = torch.from_numpy(payload["prompt_ids"]).to(device)
                comp, logp, mask = generate_rollouts(
                    gpt_model, inference, prompt_ids, **payload["kwargs"]
                )
                conn.send(
                    (
                        "rollouts",
                        (
                            comp.cpu().numpy(),
                            logp.float().cpu().numpy(),
                            mask.float().cpu().numpy(),
                        ),
                    )
                )
            else:
                raise ValueError(f"unknown message {kind!r}")
    except BaseException:
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        conn.close()


class RolloutWorkers:
    """Processes that generate rollouts, one per GPU.

    Args:
        build_fn: Called in every worker as ``build_fn(**build_kwargs[i])``;
            returns the policy (with KV caches) and its single-token
            inference object. Must be a module-level function (the workers
            are started with ``spawn``). It need not load weights:
            :meth:`sync_weights` must be called before the first
            :meth:`generate`.
        build_kwargs: One dict per worker.
        visible_gpus: ``CUDA_VISIBLE_DEVICES`` of every worker (one GPU
            each), or ``None`` entries to leave the environment alone (CPU).
            Create this object after CUDA is initialized in this process
            (e.g. after the trainer's policy is on its GPU): the variable is
            changed here while a worker starts.
        weights_path: File through which the weights are passed. It is as
            large as the model and rewritten at every sync, so a RAM disk is
            a good place.
    """

    def __init__(
        self,
        build_fn: Callable[..., Tuple[Any, Any]],
        build_kwargs: Sequence[Dict[str, Any]],
        visible_gpus: Sequence[Optional[str]],
        weights_path: Path,
    ):
        if len(build_kwargs) != len(visible_gpus):
            raise ValueError("build_kwargs and visible_gpus differ in length")
        ctx = torch.multiprocessing.get_context("spawn")
        self.weights_path = Path(weights_path)
        self._conns = []
        self._procs = []
        for kwargs, gpu in zip(build_kwargs, visible_gpus):
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_main,
                args=(child, build_fn, dict(kwargs)),
                daemon=True,
            )
            # The worker must see its GPU alone, as device 0, from its first
            # CUDA call on. Imports can make that call before any code of
            # ours runs in the worker, so the variable is set here: a spawned
            # process starts with this process's environment.
            previous = os.environ.get("CUDA_VISIBLE_DEVICES")
            if gpu is not None:
                os.environ["CUDA_VISIBLE_DEVICES"] = gpu
            try:
                proc.start()
            finally:
                if gpu is not None:
                    if previous is None:
                        del os.environ["CUDA_VISIBLE_DEVICES"]
                    else:
                        os.environ["CUDA_VISIBLE_DEVICES"] = previous
            child.close()
            self._conns.append(parent)
            self._procs.append(proc)
        # What every worker runs on, for the log
        self.devices = [self._recv(i, "ready") for i in range(len(self._procs))]

    def __len__(self) -> int:
        return len(self._procs)

    def _recv(self, worker: int, expected: str):
        try:
            kind, payload = self._conns[worker].recv()
        except EOFError:
            self._procs[worker].join(timeout=10)
            raise RuntimeError(
                f"rollout worker {worker} died "
                f"(exit code {self._procs[worker].exitcode})"
            ) from None
        if kind == "error":
            raise RuntimeError(f"rollout worker {worker} failed:\n{payload}")
        if kind != expected:
            raise RuntimeError(
                f"rollout worker {worker}: got {kind!r}, expected {expected!r}"
            )
        return payload

    def sync_weights(self, gpt_model, reset_inference: bool = False) -> None:
        """Copy the weights of `gpt_model` to all workers. Call before the
        first :meth:`generate` and after every change of the weights."""
        tmp = self.weights_path.with_name(self.weights_path.name + ".tmp")
        torch.save(gpt_model.state_dict(), tmp)
        os.replace(tmp, self.weights_path)
        for conn in self._conns:
            conn.send(
                (
                    "weights",
                    {
                        "path": str(self.weights_path),
                        "reset_inference": reset_inference,
                    },
                )
            )
        for i in range(len(self)):
            self._recv(i, "synced")

    def generate(
        self,
        prompt_ids: Sequence[torch.Tensor],
        seed: int,
        local_fn: Optional[Callable[[], Rollouts]] = None,
        **kwargs,
    ) -> Tuple[Optional[Rollouts], List[Rollouts]]:
        """Worker ``i`` generates one completion per row of ``prompt_ids[i]``
        with :func:`generate_rollouts` (`kwargs`), seeded by
        :func:`worker_seed`. `local_fn` runs in this process while the
        workers generate. Returns its result and the workers' rollouts (CPU
        tensors)."""
        if len(prompt_ids) != len(self):
            raise ValueError(f"{len(prompt_ids)} prompt batches, {len(self)} workers")
        for i, (conn, ids) in enumerate(zip(self._conns, prompt_ids)):
            conn.send(
                (
                    "generate",
                    {
                        "prompt_ids": ids.cpu().numpy(),
                        "seed": worker_seed(seed, i),
                        "kwargs": kwargs,
                    },
                )
            )
        local = local_fn() if local_fn is not None else None
        remote = [
            tuple(torch.from_numpy(a) for a in self._recv(i, "rollouts"))
            for i in range(len(self))
        ]
        return local, remote

    def close(self) -> None:
        for conn in self._conns:
            try:
                conn.send(("stop", None))
            except (BrokenPipeError, OSError):
                pass
        for proc in self._procs:
            proc.join(timeout=30)
            if proc.is_alive():
                proc.terminate()
        for path in (
            self.weights_path,
            self.weights_path.with_name(self.weights_path.name + ".tmp"),
        ):
            path.unlink(missing_ok=True)


def split_rollout_fn(
    gpt_model,
    inference,
    split: Sequence[int],
    workers: Optional[RolloutWorkers],
    seed: int,
    max_new_tokens: int,
    micro_batch: Optional[int] = None,
    pad_token_id: int = 0,
    **sample_kwargs,
) -> Callable[[torch.Tensor], Rollouts]:
    """The ``rollout_fn`` of :func:`grpo_step` for a group split as `split`:
    the first ``split[0]`` rows are generated in this process with
    `inference`, the next ``split[1]`` rows by worker 0, and so on. Every
    GPU generates in sub-batches of at most `micro_batch` rows. `seed` is
    the group's seed for the workers (:func:`worker_seed`); the rows
    generated here use the process's random state, like a group that is not
    split."""
    split = list(split)
    num_workers = 0 if workers is None else len(workers)
    if len(split) != 1 + num_workers:
        raise ValueError(
            f"split {split} needs {len(split) - 1} workers, got {num_workers}"
        )
    kwargs = dict(
        max_new_tokens=max_new_tokens,
        micro_batch=micro_batch,
        pad_token_id=pad_token_id,
        **sample_kwargs,
    )

    def rollout_fn(prompt_ids: torch.Tensor) -> Rollouts:
        if prompt_ids.shape[0] != sum(split):
            raise ValueError(
                f"{prompt_ids.shape[0]} rollouts requested, split {split} "
                f"covers {sum(split)}"
            )
        device = prompt_ids.device
        own = split[0]

        def local_fn() -> Rollouts:
            return generate_rollouts(gpt_model, inference, prompt_ids[:own], **kwargs)

        local = local_fn if own > 0 else None
        if num_workers == 0:
            return local_fn()
        bounds = [own]
        for share in split[1:]:
            bounds.append(bounds[-1] + share)
        batches = [prompt_ids[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
        first, remote = workers.generate(batches, seed, local_fn=local, **kwargs)
        parts = [] if first is None else [first]
        for comp, logp, mask in remote:
            parts.append((comp.to(device), logp.to(device), mask.to(device)))
        comp, logp, mask = merge_rollouts(parts, pad_token_id)
        if first is not None:
            logp, mask = logp.to(first[1].dtype), mask.to(first[2].dtype)
        return comp, logp, mask

    return rollout_fn
