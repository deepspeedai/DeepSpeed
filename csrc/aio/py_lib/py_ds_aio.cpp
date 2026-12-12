// Copyright (c) Microsoft Corporation.
// SPDX-License-Identifier: Apache-2.0

// DeepSpeed Team

/*
Functionality for swapping optimizer tensors to/from (NVMe) storage devices.
*/
#include <torch/extension.h>
#include "deepspeed_aio_op_desc.h"
#include "deepspeed_py_aio_handle.h"
using namespace pybind11::literals;

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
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
        .def("get_alignment", &deepspeed_aio_handle_t::get_alignment)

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

        .def("new_cpu_io_tensor",
             &deepspeed_aio_handle_t::new_cpu_io_tensor,
             "Allocate a page-aligned CPU tensor for direct I/O, page-locked only as `lock` asks.",
             "num_elem"_a,
             "example_tensor"_a,
             "lock"_a = "none",
             "huge_pages"_a = "system",
             "populate"_a = false,
             py::call_guard<py::gil_scoped_release>())

        .def("free_cpu_io_tensor",
             &deepspeed_aio_handle_t::free_cpu_locked_tensor,
             "Free a CPU tensor from new_cpu_io_tensor.",
             "tensor"_a,
             py::call_guard<py::gil_scoped_release>())

        .def("is_pinned",
             &deepspeed_aio_handle_t::is_pinned,
             "Whether the buffer is torch-pinned or page-locked by the DeepNVMe pinned-tensor "
             "manager.",
             "buffer"_a)

        .def("wait",
             &deepspeed_aio_handle_t::wait,
             "Wait for (ongoing) asynchronous operations to complete",
             py::call_guard<py::gil_scoped_release>());
}
