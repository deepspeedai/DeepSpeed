// SPDX-License-Identifier: Apache-2.0

// DeepSpeed Team

/*
Functionality for managing CPU tensors occupying page-locked memory.
TODO: Implement a full-featured manager that
1. Avoid page-locked memory leaks
2. Minimize page-locked memory usage by reducing internal fragmentation
*/

#pragma once

#include <torch/extension.h>
#include <map>
#include <memory>
#include <mutex>
#include "page_alloc.h"

struct deepspeed_pin_allocation_t {
    int64_t num_bytes;
    bool locked;
};

struct deepspeed_pin_tensor_t {
    std::map<void*, deepspeed_pin_allocation_t> _allocations;
    std::mutex _mutex;

    deepspeed_pin_tensor_t() = default;

    ~deepspeed_pin_tensor_t();

    // Process-wide shared manager so that pinned-buffer recognition is consistent
    // across every io handle (each handle references this single instance).
    // Canonical instance lives in the pin_memory extension; other ops resolve it
    // via deepspeed_pin_tensor_mgr_holder() after that extension is loaded.
    static std::shared_ptr<deepspeed_pin_tensor_t> shared();

    // Page-locked allocations; they throw if the memory cannot be locked.
    torch::Tensor alloc(const int64_t num_elem, const at::ScalarType& elem_type);
    torch::Tensor alloc(const int64_t num_elem, const torch::TensorOptions& options);

    // Page-aligned allocation for direct I/O, locked only as `alloc_options` asks.
    torch::Tensor alloc(const int64_t num_elem,
                        const torch::TensorOptions& options,
                        const ds_alloc_options_t& alloc_options);

    bool free(torch::Tensor& locked_tensor);

    // Free by allocation base address. Lets callers release the original locked
    // region even when the tensor's storage pointer has since been redirected.
    bool free(void* addr);

    // Whether the buffer lies within one page-locked allocation.
    bool is_managed(const torch::Tensor& buffer);

    // Whether the buffer lies within one allocation of this manager, locked or not.
    bool is_allocated(const torch::Tensor& buffer);

private:
    bool _contains(const torch::Tensor& buffer, const bool locked_only);
};

// Exported so async_io/gds can resolve the same manager across .so boundaries.
extern "C" void* deepspeed_pin_tensor_mgr_holder();
