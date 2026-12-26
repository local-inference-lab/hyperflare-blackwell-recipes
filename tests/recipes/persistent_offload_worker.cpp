// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

#include <async_transfer_abi.h>
#include <cuda_runtime_api.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace flare::async_transfer;
using Extents = std::vector<std::pair<uintptr_t, size_t>>;

// The checkpoint fixture has no RAM tier. The GPU can wait for a completion
// while the calling Python thread holds the GIL, including during graph replay.
class CheckpointWorker {
    ControlHeader& hdr;
    std::atomic_ref<uint32_t> state;
    std::atomic_ref<uint64_t> head;
    std::atomic_ref<uint64_t> tail;
    std::thread consumer;

    void fail(uint32_t error) {
        hdr.last_error = error;
        state.store(STATE_FAILED_DRAIN, std::memory_order_release);
    }

    void serve(int device, const Extents& extents, uint64_t* signal) {
        cudaStream_t stream;
        auto status = cudaSetDevice(device);
        if (status == cudaSuccess) status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
        if (status != cudaSuccess) return fail(status);
        const auto* ring = reinterpret_cast<const TransferCommand*>(&hdr + 1);
        auto* pool = reinterpret_cast<uint8_t*>(hdr.device_pool_base);
        auto* completions = reinterpret_cast<uint64_t*>(hdr.device_completions_base);
        uint64_t pos = 0;
        state.store(STATE_RUNNING, std::memory_order_release);
        while (state.load(std::memory_order_acquire) == STATE_RUNNING) {
            if (pos == tail.load(std::memory_order_acquire)) {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
                continue;
            }
            const auto& cmd = ring[pos % hdr.ring_capacity];
            if (cmd.opcode != OPCODE_DISK_TO_DEV || cmd.host_offset != BOUNCE_HOST_OFFSET ||
                cmd.extent_id >= extents.size() || cmd.nbytes != extents[cmd.extent_id].second ||
                cmd.device_offset > hdr.device_pool_bytes || cmd.nbytes > hdr.device_pool_bytes - cmd.device_offset ||
                cmd.completion_slot >= hdr.completion_slots || cmd.epoch != hdr.active_epoch ||
                !cmd.signal_value || (cmd.signal_value & COMPLETION_ERROR_BIT)) {
                fail(cudaErrorInvalidValue);
                break;
            }
            const auto* src = reinterpret_cast<const void*>(extents[cmd.extent_id].first);
            *signal = cmd.signal_value;
            status = cudaMemcpyAsync(pool + cmd.device_offset, src, cmd.nbytes, cudaMemcpyHostToDevice, stream);
            if (status == cudaSuccess) {
                status = cudaMemcpyAsync(completions + cmd.completion_slot, signal, sizeof(*signal),
                                         cudaMemcpyHostToDevice, stream);
            }
            if (status == cudaSuccess) status = cudaStreamSynchronize(stream);
            if (status != cudaSuccess) {
                fail(status);
                break;
            }
            hdr.bytes_disk_to_dev += cmd.nbytes;
            head.store(++pos, std::memory_order_release);
        }
        cudaStreamDestroy(stream);
    }

public:
    CheckpointWorker(uintptr_t control, int device, uint32_t capacity, uint32_t slots, uintptr_t pool,
                     size_t bytes, uintptr_t completions, uintptr_t signal, Extents extents)
        : hdr(*reinterpret_cast<ControlHeader*>(control)), state(hdr.worker_state), head(hdr.cmd_head),
          tail(hdr.cmd_tail) {
        if (state != STATE_IDLE || !capacity || !slots || extents.empty()) {
            throw std::invalid_argument("invalid checkpoint worker geometry or state");
        }
        hdr.abi_version = ABI_VERSION;
        hdr.flags = FLAG_DEVICE_COMPLETIONS;
        hdr.ring_capacity = capacity;
        hdr.completion_slots = slots;
        hdr.extent_count = extents.size();
        hdr.alignment = MIN_ALIGNMENT;
        hdr.device_pool_base = pool;
        hdr.device_pool_bytes = bytes;
        hdr.device_completions_base = completions;
        hdr.active_epoch = 1;
        consumer = std::thread(&CheckpointWorker::serve, this, device, std::move(extents),
                               reinterpret_cast<uint64_t*>(signal));
        while (state.load(std::memory_order_acquire) == STATE_IDLE) std::this_thread::yield();
        if (state != STATE_RUNNING) {
            consumer.join();
            throw std::runtime_error(cudaGetErrorString(static_cast<cudaError_t>(hdr.last_error)));
        }
    }

    std::pair<uint64_t, uint64_t> counters() {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (state.load(std::memory_order_acquire) == STATE_RUNNING) {
            const auto pos = tail.load(std::memory_order_acquire);
            if (head.load(std::memory_order_acquire) == pos) return {pos, hdr.bytes_disk_to_dev};
            if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("checkpoint DMA did not drain");
            std::this_thread::yield();
        }
        throw std::runtime_error(cudaGetErrorString(static_cast<cudaError_t>(hdr.last_error)));
    }

    void stop() {
        if (!consumer.joinable()) return;
        uint32_t expected = STATE_RUNNING;
        state.compare_exchange_strong(expected, STATE_STOPPED);
        consumer.join();
    }
    ~CheckpointWorker() { stop(); }
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<CheckpointWorker>(m, "CheckpointWorker")
        .def(pybind11::init<uintptr_t, int, uint32_t, uint32_t, uintptr_t, size_t, uintptr_t, uintptr_t, Extents>())
        .def("counters", &CheckpointWorker::counters)
        .def("stop", &CheckpointWorker::stop);
}
