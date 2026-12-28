# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import ctypes
import sys

from .builder import OpBuilder


class PinMemoryBuilder(OpBuilder):
    BUILD_VAR = "DS_BUILD_PIN_MEMORY"
    NAME = "pin_memory"

    def __init__(self):
        super().__init__(name=self.NAME)

    def absolute_name(self):
        return f'deepspeed.ops.pin_memory.{self.NAME}_op'

    def is_compatible(self, verbose=False):
        # The allocator relies on POSIX mlock/posix_memalign, which are unavailable on Windows.
        if sys.platform == "win32":
            if verbose:
                self.warning(f"{self.NAME} is only supported on POSIX platforms, not Windows.")
            return False
        return super().is_compatible(verbose)

    def sources(self):
        return [
            'csrc/pin_memory/page_alloc.cpp',
            'csrc/pin_memory/deepspeed_pin_tensor.cpp',
            'csrc/pin_memory/py_ds_pin_memory.cpp',
        ]

    def include_paths(self):
        return ['csrc/pin_memory']

    def load(self, verbose=False):
        module = super().load(verbose=verbose)
        # async_io and gds find the process-wide pin manager through the symbols this op exports.
        so_path = getattr(module, "__file__", None)
        if so_path:
            ctypes.CDLL(so_path, mode=ctypes.RTLD_GLOBAL)
        return module
