# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from ..builder import OpBuilder


class MUSAOpBuilder(OpBuilder):

    def cxx_args(self):
        CPU_ARCH = self.cpu_arch()
        SIMD_WIDTH = self.simd_width()
        return ['-O3', '-g', '-Wno-reorder', '-fopenmp', CPU_ARCH, SIMD_WIDTH]

    def extra_ldflags(self):
        return ['-fopenmp']
