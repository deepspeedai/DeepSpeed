// Copyright (c) Microsoft Corporation.
// SPDX-License-Identifier: Apache-2.0

// DeepSpeed Team

/*
Functionality for swapping optimizer tensors to/from (NVMe) storage devices.
*/
#include <torch/extension.h>
#include "deepspeed_aio_op_desc.h"
#include "deepspeed_crc32.h"
#include "deepspeed_py_aio_handle.h"
using namespace pybind11::literals;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("has_fast_crc32",
          &ds_crc32::crc32_supported,
          "Whether crc32 and copy_crc32 run on this CPU (x86-64 with PCLMULQDQ).");

    m.def(
        "crc32",
        [](const torch::Tensor& data, const uint32_t crc) {
            TORCH_CHECK(ds_crc32::crc32_supported(), "crc32 needs an x86-64 CPU with PCLMULQDQ");
            TORCH_CHECK(
                data.is_cpu() && data.is_contiguous() && data.scalar_type() == torch::kUInt8,
                "crc32 needs a contiguous uint8 CPU tensor");
            const auto src = static_cast<const uint8_t*>(data.data_ptr());
            const auto num_bytes = static_cast<size_t>(data.nbytes());
            py::gil_scoped_release release;
            return ds_crc32::crc32_update(src, num_bytes, crc, nullptr, false);
        },
        "zlib.crc32 of a contiguous uint8 CPU tensor, continuing from `crc`.",
        "data"_a,
        "crc"_a = 0);

    m.def(
        "copy_crc32",
        [](torch::Tensor& dst, const torch::Tensor& src, const uint32_t crc, const bool nt) {
            TORCH_CHECK(ds_crc32::crc32_supported(),
                        "copy_crc32 needs an x86-64 CPU with PCLMULQDQ");
            for (const auto& t : {dst, src}) {
                TORCH_CHECK(t.is_cpu() && t.is_contiguous() && t.scalar_type() == torch::kUInt8,
                            "copy_crc32 needs contiguous uint8 CPU tensors");
            }
            TORCH_CHECK(dst.nbytes() == src.nbytes(), "copy_crc32 needs tensors of equal size");
            const auto from = static_cast<const uint8_t*>(src.data_ptr());
            const auto to = static_cast<uint8_t*>(dst.data_ptr());
            const auto num_bytes = static_cast<size_t>(src.nbytes());
            py::gil_scoped_release release;
            return ds_crc32::crc32_update(from, num_bytes, crc, to, nt);
        },
        "Copies `src` to `dst` (which must not overlap it) and returns zlib.crc32 of the bytes, "
        "continuing "
        "from `crc`. With `nt`, the copy uses non-temporal stores.",
        "dst"_a,
        "src"_a,
        "crc"_a = 0,
        "nt"_a = false);

    m.def("aio_read", &deepspeed_py_aio_read, "DeepSpeed Asynchronous I/O Read");

    m.def("aio_write", &deepspeed_py_aio_write, "DeepSpeed Asynchronous I/O Write");

    py::class_<deepspeed_aio_handle_t>(m, "aio_handle")
        .def(py::init<const int, const int, const bool, const bool, const int>(),
             "AIO handle constructor",
             "block_size"_a = 1024 * 1024,
             "queue_depth"_a = 128,
             "single_submit"_a = false,
             "overlap_events"_a = false,
             "intra_op_parallelism"_a = 1)

        .def("get_block_size", &deepspeed_aio_handle_t::get_block_size)
        .def("get_queue_depth", &deepspeed_aio_handle_t::get_queue_depth)
        .def("get_single_submit", &deepspeed_aio_handle_t::get_single_submit)
        .def("get_overlap_events", &deepspeed_aio_handle_t::get_overlap_events)
        .def("get_intra_op_parallelism", &deepspeed_aio_handle_t::get_intra_op_parallelism)
        .def("get_alignment",
             py::overload_cast<>(&deepspeed_aio_handle_t::get_alignment, py::const_))
        .def("get_alignment",
             py::overload_cast<const int>(&deepspeed_aio_handle_t::get_alignment, py::const_),
             "Alignment of buffer sizes and file offsets that parallel I/O on the O_DIRECT file "
             "descriptor needs",
             "fd"_a)

        .def("read",
             &deepspeed_aio_handle_t::read,
             "Synchronous and non-parallel file read. Returns count of completed read ops",
             "buffer"_a,
             "filename"_a,
             "validate"_a,
             "file_offset"_a = 0)

        .def("write",
             &deepspeed_aio_handle_t::write,
             "Synchronous and non-parallel file write. Returns count of completed write ops",
             "buffer"_a,
             "filename"_a,
             "validate"_a,
             "file_offset"_a = 0)

        .def("pread",
             &deepspeed_aio_handle_t::pread,
             "Parallel file read with option of asynchronous completion. If synchronous, returns "
             "count of completed read ops",
             "buffer"_a,
             "filename"_a,
             "validate"_a,
             "async"_a,
             "file_offset"_a = 0,
             py::call_guard<py::gil_scoped_release>())

        .def(
            "pwrite",
            [](deepspeed_aio_handle_t& handle,
               const torch::Tensor& buffer,
               const char* filename,
               const bool validate,
               const bool async,
               const int64_t file_offset) {
                warn_consumer_ssd_writes();
                py::gil_scoped_release release;
                return handle.pwrite(buffer, filename, validate, async, file_offset);
            },
            "Parallel file write with option of asynchronous completion. If synchronous, returns "
            "count of completed write ops",
            "buffer"_a,
            "filename"_a,
            "validate"_a,
            "async"_a,
            "file_offset"_a = 0)

        .def("sync_pread",
             &deepspeed_aio_handle_t::sync_pread,
             "Synchronous parallel file read. Returns count of completed read ops",
             "buffer"_a,
             "filename"_a,
             "file_offset"_a = 0,
             py::call_guard<py::gil_scoped_release>())

        .def(
            "sync_pwrite",
            [](deepspeed_aio_handle_t& handle,
               const torch::Tensor& buffer,
               const char* filename,
               const int64_t file_offset) {
                warn_consumer_ssd_writes();
                py::gil_scoped_release release;
                return handle.sync_pwrite(buffer, filename, file_offset);
            },
            "Synchronous parallel file write. Returns count of completed write ops",
            "buffer"_a,
            "filename"_a,
            "file_offset"_a = 0)

        .def("async_pread",
             &deepspeed_aio_handle_t::async_pread,
             "Asynchronous parallel file read. Returns 0 on success. Returns 0 on success, and "
             "subsequent wait() returns count of completed ops.",
             "buffer"_a,
             "filename"_a,
             "file_offset"_a = 0)

        .def(
            "async_pwrite",
            py::overload_cast<const torch::Tensor&, const char*, const int64_t>(
                &deepspeed_aio_handle_t::async_pwrite),
            "Asynchronous parallel file write. Returns 0 on success, and subsequent wait() returns "
            "count of completed ops.",
            "buffer"_a,
            "filename"_a,
            "file_offset"_a = 0)

        .def("async_pwrite",
             py::overload_cast<const torch::Tensor&, const int, const int64_t>(
                 &deepspeed_aio_handle_t::async_pwrite),
             "Asynchronous parallel file write using opened python file object.",
             "buffer"_a,
             "fd"_a,
             "file_offset"_a = 0)

        .def("new_cpu_locked_tensor",
             &deepspeed_aio_handle_t::new_cpu_locked_tensor,
             "Allocate pinned CPU tensor.",
             "num_elem"_a,
             "example_tenosr"_a,
             py::call_guard<py::gil_scoped_release>())

        .def("free_cpu_locked_tensor",
             &deepspeed_aio_handle_t::free_cpu_locked_tensor,
             "Free pinned CPU tensor.",
             "tensor"_a,
             py::call_guard<py::gil_scoped_release>())

        .def("is_pinned",
             &deepspeed_aio_handle_t::is_pinned,
             "Whether the buffer is directly usable for DeepNVMe I/O (torch-pinned or "
             "page-locked by the DeepNVMe pinned-tensor manager).",
             "buffer"_a)

        .def("wait",
             &deepspeed_aio_handle_t::wait,
             "Wait for (ongoing) asynchronous operations to complete",
             py::call_guard<py::gil_scoped_release>());
}
