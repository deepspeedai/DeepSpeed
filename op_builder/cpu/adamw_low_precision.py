# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

from .builder import CPUOpBuilder


class CPUAdamWLowPrecisionBuilder(CPUOpBuilder):
    BUILD_VAR = "DS_BUILD_CPU_ADAMW_LOW_PRECISION"
    NAME = "cpu_adamw_low_precision"

    def __init__(self):
        super().__init__(name=self.NAME)

    def absolute_name(self):
        return f"deepspeed.ops.adam.{self.NAME}_op"

    def sources(self):
        return ["csrc/adam/cpu_adamw_low_precision.cpp"]

    def include_paths(self):
        return []

    def cxx_args(self):
        # sqrt is defined for nonnegative moments; no errno side effect is
        # required. Keep IEEE values/rounding rather than enabling fast-math.
        return super().cxx_args() + ["-ffp-contract=off", "-fno-math-errno"]

    def extra_ldflags(self):
        return ["-fopenmp"]
