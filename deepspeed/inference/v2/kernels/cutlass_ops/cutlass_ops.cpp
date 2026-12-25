// Copyright (c) Microsoft Corporation.
// SPDX-License-Identifier: Apache-2.0

// DeepSpeed Team

#include <torch/extension.h>

#include "moe_gemm.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    // moe_gemm.h
    m.def("moe_gemm", &moe_gemm, "MultiGEMM for MoE (16-bit weights)");
}
