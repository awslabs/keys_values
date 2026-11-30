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
Single-device and data-parallel runtimes for the RL / benchmark example drivers.

The drivers used `lightning.Fabric(devices=1, ...)` only for three things: the
target device, `init_module(empty_init=True)` at the run precision, and
`load_checkpoint`. Lightning Fabric was removed from the library (#167); this
is the minimal replacement on top of `keys_values.finetune.utils`, so the call
sites (`fabric.device`, `with fabric.init_module(...)`) stay unchanged.

`Distributed` is the data-parallel counterpart (one process per GPU under
`torchrun`, see `docs/rl/DATA_PARALLEL_PLAN.md`). It exposes the same
interface as `SingleDevice` plus the few collectives the GRPO driver needs:
`barrier`, `all_reduce_grads_` (in-place SUM over `p.grad`),
`broadcast_params_`, `all_gather_object` and `close`. `SingleDevice`
implements those as no-ops (rank 0 of a world of 1), so the driver has a
single code path. This module must not import `keys_values.distributed.fabric`
(it depends on Lightning).
"""

import atexit
import os
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import timedelta
from typing import Iterable, List, Optional

import torch
import torch.distributed as dist

from keys_values.finetune.utils import init_module


@dataclass(frozen=True)
class SingleDevice:
    device: torch.device
    precision: str
    rank: int = 0
    world_size: int = 1

    @staticmethod
    def create(accelerator: str) -> "SingleDevice":
        """`accelerator` is "cpu" or "cuda". Same precision rule as before:
        fp32 on CPU, bf16 on GPU."""
        if accelerator == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("--device cuda requested but CUDA is not available")
            return SingleDevice(torch.device("cuda", 0), "bf16-true")
        if accelerator == "cpu":
            return SingleDevice(torch.device("cpu"), "32-true")
        raise ValueError(f"accelerator={accelerator!r}, must be 'cpu' or 'cuda'")

    def init_module(self, empty_init: bool = False) -> AbstractContextManager:
        return init_module(
            empty_init=empty_init, precision=self.precision, device=self.device
        )

    def is_main(self) -> bool:
        return True

    def barrier(self) -> None:
        pass

    def all_reduce_grads_(self, params: Iterable[torch.nn.Parameter]) -> None:
        pass

    def broadcast_params_(
        self, params: Iterable[torch.nn.Parameter], src: int = 0
    ) -> None:
        pass

    def all_gather_object(self, obj) -> List:
        return [obj]

    def close(self) -> None:
        pass


def _destroy_process_group() -> None:
    # PyTorch >= 2.4 warns about an undestroyed process group at exit.
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


@dataclass(frozen=True)
class Distributed:
    """Data-parallel runtime: one process per device, launched by `torchrun`.

    `create` reads `RANK`, `WORLD_SIZE` and `LOCAL_RANK` from the environment
    (torchrun sets them), initializes the process group (`nccl` on CUDA,
    `gloo` on CPU) and registers a guarded `destroy_process_group` at exit.
    """

    device: torch.device
    precision: str
    rank: int
    world_size: int
    local_rank: int

    @staticmethod
    def create(
        accelerator: str,
        timeout_hours: float = 6.0,
        init_method: Optional[str] = None,
    ) -> "Distributed":
        try:
            rank = int(os.environ["RANK"])
            world_size = int(os.environ["WORLD_SIZE"])
            local_rank = int(os.environ["LOCAL_RANK"])
        except KeyError as e:
            raise RuntimeError(
                f"Distributed.create: environment variable {e.args[0]} is not set; "
                "launch with torchrun (it sets RANK, WORLD_SIZE and LOCAL_RANK)"
            ) from None
        if accelerator == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("--device cuda requested but CUDA is not available")
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            precision = "bf16-true"
            dist.init_process_group(
                "nccl",
                init_method=init_method,
                rank=rank,
                world_size=world_size,
                timeout=timedelta(hours=timeout_hours),
                device_id=device,
            )
        elif accelerator == "cpu":
            device = torch.device("cpu")
            precision = "32-true"
            dist.init_process_group(
                "gloo",
                init_method=init_method,
                rank=rank,
                world_size=world_size,
                timeout=timedelta(hours=timeout_hours),
            )
        else:
            raise ValueError(f"accelerator={accelerator!r}, must be 'cpu' or 'cuda'")
        atexit.register(_destroy_process_group)
        return Distributed(device, precision, rank, world_size, local_rank)

    def init_module(self, empty_init: bool = False) -> AbstractContextManager:
        return init_module(
            empty_init=empty_init, precision=self.precision, device=self.device
        )

    def is_main(self) -> bool:
        return self.rank == 0

    def barrier(self) -> None:
        dist.barrier()

    def all_reduce_grads_(self, params: Iterable[torch.nn.Parameter]) -> None:
        """In-place SUM of every `p.grad` across ranks, in the grad's dtype.
        Every rank keeps `grad_scale = 1/PPU`, so the sum over ranks equals
        the single-process gradient (see DATA_PARALLEL_PLAN.md)."""
        for p in params:
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)

    def broadcast_params_(
        self, params: Iterable[torch.nn.Parameter], src: int = 0
    ) -> None:
        for p in params:
            dist.broadcast(p.data, src)

    def all_gather_object(self, obj) -> List:
        out: List = [None] * self.world_size
        dist.all_gather_object(out, obj)
        return out

    def close(self) -> None:
        _destroy_process_group()
