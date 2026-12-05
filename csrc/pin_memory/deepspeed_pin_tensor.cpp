// SPDX-License-Identifier: Apache-2.0

// DeepSpeed Team

/*
Functionality for managing CPU tensors occupying page-locked memory.
*/

#include "deepspeed_pin_tensor.h"

#include <sys/mman.h>

using namespace std;

deepspeed_pin_tensor_t::~deepspeed_pin_tensor_t()
{
    for (auto iter = _allocations.begin(); iter != _allocations.end(); ++iter) {
        if (iter->second.locked) { munlock(iter->first, iter->second.num_bytes); }
        std::free((void*)iter->first);
    }
    _allocations.clear();
}

std::shared_ptr<deepspeed_pin_tensor_t> deepspeed_pin_tensor_t::shared()
{
    static auto mgr = std::make_shared<deepspeed_pin_tensor_t>();
    return mgr;
}

extern "C" void* deepspeed_pin_tensor_mgr_holder()
{
    // Heap-allocate the shared_ptr so its control block outlives any transient
    // copies made by other extensions that resolve this symbol via dlsym.
    static auto* holder =
        new std::shared_ptr<deepspeed_pin_tensor_t>(deepspeed_pin_tensor_t::shared());
    return static_cast<void*>(holder);
}

torch::Tensor deepspeed_pin_tensor_t::alloc(const int64_t num_elem,
                                            const torch::TensorOptions& options,
                                            const ds_alloc_options_t& alloc_options)
{
    const auto scalar_dtype = torch::typeMetaToScalarType(options.dtype());
    const auto num_bytes = num_elem * torch::elementSize(scalar_dtype);
    bool locked;
    auto buffer = ds_page_aligned_alloc(num_bytes, alloc_options, locked);
    TORCH_CHECK(buffer != nullptr,
                "DeepSpeed failed to allocate ",
                num_bytes,
                alloc_options.lock == ds_lock_mode::required ? " bytes of page-locked memory"
                                                             : " bytes of page-aligned memory");

    {
        std::lock_guard<std::mutex> guard(_mutex);
        _allocations[buffer] = {num_bytes, locked};
    }

    return at::from_blob(buffer, static_cast<int64_t>(num_elem), options);
}

torch::Tensor deepspeed_pin_tensor_t::alloc(const int64_t num_elem,
                                            const torch::TensorOptions& options)
{
    return alloc(num_elem, options, ds_alloc_options_t());
}

torch::Tensor deepspeed_pin_tensor_t::alloc(const int64_t num_elem, const at::ScalarType& elem_type)
{
    auto options = torch::TensorOptions().dtype(elem_type).device(torch::kCPU).requires_grad(false);
    return alloc(num_elem, options);
}

bool deepspeed_pin_tensor_t::free(torch::Tensor& locked_tensor)
{
    return free(locked_tensor.data_ptr());
}

bool deepspeed_pin_tensor_t::free(void* addr)
{
    std::lock_guard<std::mutex> guard(_mutex);
    auto iter = _allocations.find(addr);
    if (iter != _allocations.end()) {
        if (iter->second.locked) { munlock(addr, iter->second.num_bytes); }
        std::free(addr);
        _allocations.erase(iter);
        return true;
    }

    return false;
}

bool deepspeed_pin_tensor_t::is_managed(const torch::Tensor& buffer)
{
    return _contains(buffer, true);
}

bool deepspeed_pin_tensor_t::is_allocated(const torch::Tensor& buffer)
{
    return _contains(buffer, false);
}

bool deepspeed_pin_tensor_t::_contains(const torch::Tensor& buffer, const bool locked_only)
{
    if (!buffer.is_cpu()) { return false; }
    std::lock_guard<std::mutex> guard(_mutex);
    // Range check (not exact base match) so slices/views of an allocation are
    // still recognized, matching torch's is_pinned() semantics. Require the
    // buffer's full byte extent to fall within a single allocation; a buffer
    // that starts inside one but ends past it would have a foreign tail.
    const char* ptr = (char*)buffer.data_ptr();
    const char* end = ptr + buffer.nbytes();
    for (const auto& iter : _allocations) {
        const char* base = (char*)iter.first;
        if ((iter.second.locked || !locked_only) && base <= ptr &&
            end <= base + iter.second.num_bytes) {
            return true;
        }
    }
    return false;
}
