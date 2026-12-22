# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

# Host pin_memory is accelerator-agnostic; reuse the top-level builder.
from ..pin_memory import PinMemoryBuilder

__all__ = ["PinMemoryBuilder"]
