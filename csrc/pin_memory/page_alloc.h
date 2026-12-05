// SPDX-License-Identifier: Apache-2.0

// DeepSpeed Team

/*
Page-aligned host allocation with optional mlock, independent of libaio.
*/

#pragma once

#include <cstdint>

enum class ds_lock_mode {
    none,         // never mlock
    best_effort,  // mlock if the RLIMIT_MEMLOCK allows, otherwise return the buffer unlocked
    required,     // fail the allocation if mlock fails
};

enum class ds_huge_pages {
    system,  // leave transparent huge pages to the system setting
    on,      // MADV_HUGEPAGE, and align the buffer to a huge page
    off,     // MADV_NOHUGEPAGE
};

struct ds_alloc_options_t {
    ds_lock_mode lock = ds_lock_mode::required;
    ds_huge_pages huge_pages = ds_huge_pages::system;
    // Fault in and zero every page now, without locking, so the first I/O does not fault inside
    // io_submit.
    bool populate = false;
};

void* ds_page_aligned_alloc(const int64_t size, const bool lock = false);

// Returns nullptr if the allocation fails, or if mlock fails with ds_lock_mode::required. `locked`
// reports whether the buffer is page-locked.
void* ds_page_aligned_alloc(const int64_t size, const ds_alloc_options_t& options, bool& locked);
