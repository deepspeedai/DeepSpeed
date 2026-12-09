# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""vLLM worker-side weight transfer engine for a colocated DeepSpeed trainer.

Imported by vLLM's ``WeightTransferEngineFactory`` inside the worker. It needs
vLLM; :mod:`deepspeed.runtime.rollout.vllm_weight_transfer` holds the parts
that do not.
"""

from dataclasses import dataclass

from vllm.distributed.weight_transfer.base import (WeightTransferEngine, WeightTransferInitInfo,
                                                   WeightTransferUpdateInfo)

from deepspeed.runtime.rollout.vllm_weight_transfer import MAILBOX, load_from_mailbox


@dataclass
class DeepSpeedLocalInitInfo(WeightTransferInitInfo):
    """No rendezvous: trainer and worker share the process."""


@dataclass
class DeepSpeedLocalUpdateInfo(WeightTransferUpdateInfo):
    token: str


class DeepSpeedLocalWeightTransferEngine(WeightTransferEngine[DeepSpeedLocalInitInfo, DeepSpeedLocalUpdateInfo]):
    """Loads weights the trainer parked in the process-local mailbox.

    Checkpoint-format weights, so the update runs inside vLLM's layerwise
    reload (``start_reload`` / ``finish_reload``), as the IPC backend does.
    """

    init_info_cls = DeepSpeedLocalInitInfo
    update_info_cls = DeepSpeedLocalUpdateInfo
    supports_draft_weight_update = False

    def init_transfer_engine(self, init_info: DeepSpeedLocalInitInfo) -> None:
        return None

    def start_weight_update(self) -> None:
        from vllm.model_executor.model_loader.reload import start_reload

        start_reload(self.model)

    def finish_weight_update(self) -> None:
        from vllm.model_executor.model_loader.reload import finish_reload

        finish_reload(self.model, self.model_config, self.device)

    def receive_weights(self, update_info: DeepSpeedLocalUpdateInfo) -> None:
        load_from_mailbox(self.model, update_info.token)

    def shutdown(self) -> None:
        MAILBOX.clear()
