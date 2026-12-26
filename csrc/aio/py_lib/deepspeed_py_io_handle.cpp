// Copyright (c) Microsoft Corporation.
// SPDX-License-Identifier: Apache-2.0

// DeepSpeed Team

/*
Functionality for swapping optimizer tensors to/from (NVMe) storage devices.
*/

#include "deepspeed_py_io_handle.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include "deepspeed_aio_op_desc.h"

#define O_DIRECT_ALIGNMENT 512

using namespace std;

static void _start_aio_thread(std::shared_ptr<struct deepspeed_aio_thread_t> ctxt) { ctxt->run(); }

static bool is_valid_bytes_to_read(const char* filename,
                                   const int64_t file_offset,
                                   const int64_t num_bytes_to_read)
{
    int64_t num_file_bytes;
    if (-1 == get_file_size(filename, num_file_bytes)) {
        const auto error_code = errno;
        report_file_error(filename, " fstat for read", error_code);
        return false;
    }
    if ((file_offset + num_bytes_to_read) > num_file_bytes) {
        std::cout << filename << ": file_offset + buffer nbytes > file bytes "
                  << (file_offset + num_bytes_to_read) << " > " << num_file_bytes << std::endl;
    }
    assert((file_offset + num_bytes_to_read) <= num_file_bytes);
    return true;
}

deepspeed_io_handle_t::deepspeed_io_handle_t(const int block_size,
                                             const int queue_depth,
                                             const bool single_submit,
                                             const bool overlap_events,
                                             const int intra_op_parallelism)
    : _aio_ctxt(new aio_context(block_size, queue_depth)),
      _single_submit(single_submit),
      _overlap_events(overlap_events),
      _intra_op_parallelism(intra_op_parallelism),
      _aio_config(block_size, queue_depth, single_submit, overlap_events, false),
      _num_pending_ops(0),
      _pinned_tensor_mgr(deepspeed_pin_tensor_t::shared())
{
    for (auto i = 0; i < intra_op_parallelism; ++i) {
        _thread_contexts.push_back(std::make_shared<deepspeed_aio_thread_t>(i, _aio_config));
    }

    for (auto& ctxt : _thread_contexts) {
        _threads.push_back(std::thread(_start_aio_thread, ctxt));
    }
}

deepspeed_io_handle_t::~deepspeed_io_handle_t()
{
    const auto stop_and_join = [this]() {
        _stop_threads();
        for (auto& thr : _threads) { thr.join(); }
    };

    if (PyGILState_Check()) {
        py::gil_scoped_release release;
        stop_and_join();
    } else {
        stop_and_join();
    }
}

const int deepspeed_io_handle_t::get_block_size() const
{
    return _aio_ctxt ? _aio_ctxt->_block_size : -1;
}

const int deepspeed_io_handle_t::get_queue_depth() const
{
    return _aio_ctxt ? _aio_ctxt->_queue_depth : -1;
}

const bool deepspeed_io_handle_t::get_single_submit() const { return _single_submit; }

const bool deepspeed_io_handle_t::get_overlap_events() const { return _overlap_events; }

const int deepspeed_io_handle_t::get_intra_op_parallelism() const { return _intra_op_parallelism; }

const int deepspeed_io_handle_t::get_alignment() const
{
    return _intra_op_parallelism * O_DIRECT_ALIGNMENT;
}

int64_t deepspeed_io_handle_t::get_alignment(const int fd) const
{
    return _intra_op_parallelism * std::max({static_cast<int64_t>(O_DIRECT_ALIGNMENT),
                                             get_io_offset_alignment(fd),
                                             get_io_memory_alignment(fd)});
}

int deepspeed_io_handle_t::read(torch::Tensor& buffer,
                                const char* filename,
                                const bool validate,
                                const int64_t file_offset)
{
    const auto start_time = std::chrono::high_resolution_clock::now();

    assert(_aio_ctxt);

    int64_t num_file_bytes;
    if (-1 == get_file_size(filename, num_file_bytes)) {
        const auto error_code = errno;
        report_file_error(filename, " fstat for read", error_code);
        return -1;
    }
    assert(static_cast<int64_t>(buffer.nbytes()) == num_file_bytes);

    const auto fd = open_file(filename, true);
    if (fd == -1) { return -1; }
    if (!_is_valid_io_alignment(true, buffer, fd, file_offset, 1, true)) {
        close(fd);
        return -1;
    }

    auto read_buffer = (char*)buffer.data_ptr();
    std::unique_ptr<io_xfer_ctxt> xfer_ctxt(
        new io_xfer_ctxt(fd, file_offset, 0, num_file_bytes, read_buffer));

    const auto error_code =
        _aio_config._overlap_events
            ? do_aio_operation_overlap(true, _aio_ctxt, xfer_ctxt, &_aio_config, nullptr)
            : do_aio_operation_sequential(true, _aio_ctxt, xfer_ctxt, &_aio_config, nullptr);

    close(fd);
    if (error_code != 0) {
        report_file_error(filename, " read", -error_code);
        return -1;
    }
    const std::chrono::duration<double> aio_time =
        std::chrono::high_resolution_clock::now() - start_time;

    if (validate) { validate_aio_operation(true, filename, read_buffer, num_file_bytes); }
    const std::chrono::duration<double> fn_time =
        std::chrono::high_resolution_clock::now() - start_time;
    std::cout << "Elapsed time(usec): " << "aio = " << aio_time.count() * 1e6
              << " call = " << fn_time.count() * 1e6 << std::endl;
    return 0;
}

int deepspeed_io_handle_t::write(const torch::Tensor& buffer,
                                 const char* filename,
                                 const bool validate,
                                 const int64_t file_offset)
{
    assert(_aio_ctxt);

    const auto start_time = std::chrono::high_resolution_clock::now();

    const auto fd = open_file(filename, false);
    if (fd == -1) { return -1; }
    if (!_is_valid_io_alignment(false, buffer, fd, file_offset, 1, true)) {
        close(fd);
        return -1;
    }
    warn_consumer_ssd_writes();

    auto write_buffer = (char*)buffer.data_ptr();
    const auto num_write_bytes = static_cast<int64_t>(buffer.nbytes());
    std::unique_ptr<io_xfer_ctxt> xfer_ctxt(
        new io_xfer_ctxt(fd, file_offset, 0, num_write_bytes, write_buffer));

    const auto error_code =
        _aio_config._overlap_events
            ? do_aio_operation_overlap(false, _aio_ctxt, xfer_ctxt, &_aio_config, nullptr)
            : do_aio_operation_sequential(false, _aio_ctxt, xfer_ctxt, &_aio_config, nullptr);
    const std::chrono::duration<double> aio_time =
        std::chrono::high_resolution_clock::now() - start_time;

    close(fd);
    if (error_code != 0) {
        report_file_error(filename, " write", -error_code);
        return -1;
    }

    if (validate) { validate_aio_operation(false, filename, write_buffer, num_write_bytes); }

    const std::chrono::duration<double> fn_time =
        std::chrono::high_resolution_clock::now() - start_time;
    std::cout << "Elapsed time(usec): " << "aio = " << aio_time.count() * 1e6
              << " call = " << fn_time.count() * 1e6 << std::endl;
    return 0;
}

void deepspeed_io_handle_t::_schedule_aio_work_locked(
    std::shared_ptr<struct io_op_desc_t> scheduled_op)
{
    for (auto& ctxt : _thread_contexts) {
        {
            std::lock_guard<std::mutex> lock(ctxt->_work_sync._mutex);
            ctxt->_work_queue.push(scheduled_op);
        }
        ctxt->_work_sync._cond_var.notify_one();
    }
    _num_pending_ops++;
}

std::shared_ptr<struct io_op_desc_t> deepspeed_io_handle_t::_wait_for_aio_work()
{
    std::shared_ptr<struct io_op_desc_t> completed_op = nullptr;
    for (auto& ctxt : _thread_contexts) {
        std::unique_lock<std::mutex> lock(ctxt->_complete_sync._mutex);
        ctxt->_complete_sync._cond_var.wait(lock,
                                            [ctxt] { return !ctxt->_complete_queue.empty(); });
        completed_op = ctxt->_complete_queue.front();
        ctxt->_complete_queue.pop();
    }
    return completed_op;
}

void deepspeed_io_handle_t::_stop_threads()
{
    std::lock_guard<std::mutex> lock(_handle_mutex);
    assert(0 == _num_pending_ops);
    for (auto& ctxt : _thread_contexts) {
        {
            std::lock_guard<std::mutex> lock(ctxt->_work_sync._mutex);
            ctxt->_time_to_exit = true;
        }
        ctxt->_work_sync._cond_var.notify_one();
    }
}

int deepspeed_io_handle_t::wait()
{
    std::lock_guard<std::mutex> lock(_handle_mutex);
    return _wait_locked();
}

int deepspeed_io_handle_t::_wait_locked()
{
    assert(_num_pending_ops > 0);
    auto num_completed_ops = 0;
    std::string error_message;
    std::exception_ptr finish_error = nullptr;

    // Complete every pending op, also after one failed, so that the handle can be used again.
    while (_num_pending_ops > 0) {
        auto completed_op = _wait_for_aio_work();

        try {
            if (completed_op->_validate) { completed_op->validate(); }

            completed_op->finish();
        } catch (...) {
            if (!finish_error) { finish_error = std::current_exception(); }
        }

        if (!completed_op->_filename.empty()) { close(completed_op->_fd); }

        const auto error_code = completed_op->_error_code.load();
        if (error_code != 0 && error_message.empty()) {
            const auto file = completed_op->_filename.empty()
                                  ? "fd " + std::to_string(completed_op->_fd)
                                  : completed_op->_filename;
            error_message = std::string(completed_op->_read_op ? "read from " : "write to ") +
                            file + " failed: " + strerror(-error_code);
        }

        --_num_pending_ops;
        ++num_completed_ops;
    }

    if (!error_message.empty()) { throw std::runtime_error("deepspeed_aio: " + error_message); }
    if (finish_error) { std::rethrow_exception(finish_error); }
    return num_completed_ops;
}

bool deepspeed_io_handle_t::_is_valid_parallel_aio_op(const bool read_op, const int64_t num_bytes)
{
    const auto op_string = read_op ? "Read" : "Write";
    if (num_bytes % get_intra_op_parallelism()) {
        std::cout << "deepspeed_aio failure: parallel " << op_string << " num_bytes = " << num_bytes
                  << " not divisible by intra op parallelism = " << get_intra_op_parallelism()
                  << std::endl;
        return false;
    }

    return true;
}

bool deepspeed_io_handle_t::_is_valid_io_alignment(const bool read_op,
                                                   const torch::Tensor& buffer,
                                                   const int fd,
                                                   const int64_t file_offset,
                                                   const int num_threads,
                                                   const bool direct_buffer) const
{
    // GDS transfers device buffers through cuFile, which handles unaligned requests.
    if (buffer.is_cuda()) { return true; }

    // Each thread transfers bytes_per_thread from file_offset + tid * bytes_per_thread, in requests
    // of up to block_size, so every request offset and length is aligned if these are.
    const auto offset_alignment = get_io_offset_alignment(fd);
    const auto memory_alignment = get_io_memory_alignment(fd);
    const auto request_alignment = std::max(offset_alignment, memory_alignment);
    const auto bytes_per_thread = static_cast<int64_t>(buffer.nbytes()) / num_threads;
    const auto block_size = static_cast<int64_t>(_aio_config._block_size);
    const auto buffer_address = reinterpret_cast<uintptr_t>(buffer.data_ptr());

    std::string error;
    if (file_offset % offset_alignment) {
        error = "file_offset = " + std::to_string(file_offset) + " is not a multiple of " +
                std::to_string(offset_alignment);
    } else if (bytes_per_thread % request_alignment) {
        error = "num_bytes per thread = " + std::to_string(bytes_per_thread) +
                " is not a multiple of " + std::to_string(request_alignment);
    } else if (bytes_per_thread > block_size && block_size % request_alignment) {
        error = "block_size = " + std::to_string(block_size) + " is not a multiple of " +
                std::to_string(request_alignment);
    } else if (direct_buffer && buffer_address % memory_alignment) {
        error = "buffer address is not a multiple of " + std::to_string(memory_alignment);
    }
    if (error.empty()) { return true; }

    std::cout << "deepspeed_aio failure: " << (read_op ? "Read " : "Write ") << error
              << ", which direct I/O on this file requires" << std::endl;
    return false;
}

std::shared_ptr<struct io_op_desc_t> deepspeed_io_handle_t::_create_io_op_desc(
    const bool read_op,
    const torch::Tensor& buffer,
    const int fd,
    const char* filename,
    const bool validate,
    const int64_t file_offset)
{
    return std::make_shared<cpu_op_desc_t>(_pinned_tensor_mgr,
                                           read_op,
                                           buffer,
                                           fd,
                                           filename,
                                           _intra_op_parallelism,
                                           validate,
                                           file_offset);
}

int deepspeed_io_handle_t::_pread(const torch::Tensor& buffer,
                                  const int fd,
                                  const char* filename,
                                  const bool validate,
                                  const bool async,
                                  const int64_t file_offset)
{
    std::lock_guard<std::mutex> lock(_handle_mutex);
    auto scheduled_op = _create_io_op_desc(true, buffer, fd, filename, validate, file_offset);
    _schedule_aio_work_locked(scheduled_op);

    if (async) { return 0; }

    return _wait_locked();
}

int deepspeed_io_handle_t::pread(const torch::Tensor& buffer,
                                 const char* filename,
                                 const bool validate,
                                 const bool async,
                                 const int64_t file_offset)
{
    const auto buffer_bytes = static_cast<int64_t>(buffer.nbytes());

    if (!is_valid_bytes_to_read(filename, file_offset, buffer_bytes)) { return -1; }

    if (!_is_valid_parallel_aio_op(true, buffer_bytes)) { return -1; }

    const auto fd = open_file(filename, true);
    if (fd == -1) { return -1; }
    if (!_is_valid_io_alignment(true, buffer, fd, file_offset, _intra_op_parallelism, false)) {
        close(fd);
        return -1;
    }

    return _pread(buffer, fd, filename, validate, async, file_offset);
}

int deepspeed_io_handle_t::_pwrite(const torch::Tensor& buffer,
                                   const int fd,
                                   const char* filename,
                                   const bool validate,
                                   const bool async,
                                   const int64_t file_offset)
{
    std::lock_guard<std::mutex> lock(_handle_mutex);
    auto scheduled_op = _create_io_op_desc(false, buffer, fd, filename, validate, file_offset);
    _schedule_aio_work_locked(scheduled_op);

    if (async) { return 0; }

    return _wait_locked();
}

int deepspeed_io_handle_t::pwrite(const torch::Tensor& buffer,
                                  const char* filename,
                                  const bool validate,
                                  const bool async,
                                  const int64_t file_offset)
{
    const auto num_write_bytes = static_cast<int64_t>(buffer.nbytes());

    if (!_is_valid_parallel_aio_op(false, num_write_bytes)) { return -1; }

    const auto fd = open_file(filename, false);
    if (fd == -1) { return -1; }
    if (!_is_valid_io_alignment(false, buffer, fd, file_offset, _intra_op_parallelism, false)) {
        close(fd);
        return -1;
    }

    return _pwrite(buffer, fd, filename, validate, async, file_offset);
}

int deepspeed_io_handle_t::sync_pread(torch::Tensor& buffer,
                                      const char* filename,
                                      const int64_t file_offset)
{
    return pread(buffer, filename, false, false, file_offset);
}

int deepspeed_io_handle_t::sync_pwrite(const torch::Tensor& buffer,
                                       const char* filename,
                                       const int64_t file_offset)
{
    return pwrite(buffer, filename, false, false, file_offset);
}

int deepspeed_io_handle_t::async_pread(torch::Tensor& buffer,
                                       const char* filename,
                                       const int64_t file_offset)
{
    return pread(buffer, filename, false, true, file_offset);
}

int deepspeed_io_handle_t::async_pwrite(const torch::Tensor& buffer,
                                        const char* filename,
                                        const int64_t file_offset)
{
    return pwrite(buffer, filename, false, true, file_offset);
}

int deepspeed_io_handle_t::async_pwrite(const torch::Tensor& buffer,
                                        const int fd,
                                        const int64_t file_offset = 0)
{
    const auto num_write_bytes = static_cast<int64_t>(buffer.nbytes());
    if (!_is_valid_parallel_aio_op(false, num_write_bytes)) { return -1; }
    if (!_is_valid_io_alignment(false, buffer, fd, file_offset, _intra_op_parallelism, false)) {
        return -1;
    }

    return _pwrite(buffer, fd, nullptr, false, true, file_offset);
}

at::Tensor deepspeed_io_handle_t::new_cpu_locked_tensor(const int64_t num_elem,
                                                        const torch::Tensor& example_tensor)
{
    std::lock_guard<std::mutex> lock(_handle_mutex);
    return _pinned_tensor_mgr->alloc(num_elem, example_tensor.scalar_type());
}

bool deepspeed_io_handle_t::free_cpu_locked_tensor(torch::Tensor& locked_tensor)
{
    std::lock_guard<std::mutex> lock(_handle_mutex);
    return _pinned_tensor_mgr->free(locked_tensor);
}

bool deepspeed_io_handle_t::is_pinned(const torch::Tensor& buffer)
{
    // Whether the buffer is page-locked: torch-pinned or page-locked by the DeepNVMe manager.
    // (A pageable CPU buffer is also read and written directly when it is contiguous and aligned.)
    // Reporting only is_managed() would misclassify torch-pinned buffers (e.g. ZeRO-3's fp16
    // flat CPU memory) as unpinned and force the extra swap-buffer path.
    return buffer.is_pinned() || _pinned_tensor_mgr->is_managed(buffer);
}
