// SPDX-License-Identifier: Apache-2.0

// DeepSpeed Team

#include "page_alloc.h"

#include <sys/mman.h>
#include <unistd.h>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iostream>

#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

static constexpr size_t HUGE_PAGE_BYTES = 2 << 20;

static void advise(void* ptr, const size_t num_bytes, const int advice, const char* name)
{
    if (madvise(ptr, num_bytes, advice) != 0) {
        const auto error = errno;
        std::cerr << "madvise(" << name << ") of " << num_bytes
                  << " bytes failed: " << strerror(error) << std::endl;
    }
}

void* ds_page_aligned_alloc(const int64_t size, const bool lock)
{
    ds_alloc_options_t options;
    options.lock = lock ? ds_lock_mode::required : ds_lock_mode::none;
    bool locked;
    return ds_page_aligned_alloc(size, options, locked);
}

void* ds_page_aligned_alloc(const int64_t size, const ds_alloc_options_t& options, bool& locked)
{
    locked = false;
    const auto page_bytes = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    const auto alignment = options.huge_pages == ds_huge_pages::on ? HUGE_PAGE_BYTES : page_bytes;

    void* ptr;
    if (posix_memalign(&ptr, alignment, size)) { return nullptr; }

    // The advice must precede the first touch, which mlock and populate both do.
    const auto advise_bytes =
        (static_cast<size_t>(size) + page_bytes - 1) / page_bytes * page_bytes;
    if (options.huge_pages == ds_huge_pages::on) {
        advise(ptr, advise_bytes, MADV_HUGEPAGE, "MADV_HUGEPAGE");
    } else if (options.huge_pages == ds_huge_pages::off) {
        advise(ptr, advise_bytes, MADV_NOHUGEPAGE, "MADV_NOHUGEPAGE");
    }

    if (options.lock != ds_lock_mode::none) {
        if (mlock(ptr, size) == 0) {
            locked = true;
            return ptr;
        }
        const auto mlock_error = errno;
        std::cerr << "mlock of " << size << " bytes failed: " << strerror(mlock_error)
                  << (options.lock == ds_lock_mode::required ? "" : "; using the buffer unlocked")
                  << std::endl;
        if (options.lock == ds_lock_mode::required) {
            free(ptr);
            return nullptr;
        }
    }

    if (options.populate && madvise(ptr, advise_bytes, MADV_POPULATE_WRITE) != 0) {
        // Kernels before 5.14 lack MADV_POPULATE_WRITE; writing one byte per page faults them in
        // the same way.
        auto bytes = static_cast<volatile char*>(ptr);
        for (int64_t offset = 0; offset < size; offset += page_bytes) { bytes[offset] = 0; }
    }
    return ptr;
}
