// the D2H readback the scheduler queues when a hosted-MoE input lives on the CPU, i.e.
// ggml_backend_cuda_get_tensor_async. under the HRX runtime a DMA on a busy compute stream runs at
// ~30 MB/s, so GGML_CUDA_HRX_GET_KERNEL=1 sends those reads through a copy kernel instead. both routes
// must return the same bytes, into a pinned or a pageable destination, at any byte offset, and keep the
// order of the stream they are queued on.
//
// the knob is inert on a runtime that is not HRX, so run this under both runtimes with and without it:
// four runs, all of them required to pass.

#include "testing.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef _WIN32
#    include <dlfcn.h>
#endif

namespace {

size_t mib(size_t n) {
    return n * 1024 * 1024;
}

std::vector<uint8_t> pattern(size_t n, uint32_t seed) {
    std::vector<uint8_t> d(n);
    uint32_t x = seed;
    for (size_t i = 0; i < n; ++i) {
        x = x * 1664525u + 1013904223u;
        d[i] = (uint8_t) (x >> 24);
    }
    return d;
}

struct device {
    ggml_backend_t       backend = nullptr;
    ggml_context *       ctx     = nullptr;
    ggml_backend_buffer_t dev    = nullptr;   // the tensor's device storage
    ggml_backend_buffer_t host   = nullptr;   // pinned host storage, from the GPU device's host buft
    ggml_tensor *        tensor  = nullptr;
    size_t               size    = 0;

    bool init(size_t size_) {
        backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!backend) {
            return false;
        }

        const ggml_init_params params = { /* .mem_size = */ 4096, /* .mem_buffer = */ nullptr, /* .no_alloc = */ true };
        ctx = ggml_init(params);
        if (!ctx) {
            return false;
        }

        size = size_;
        dev  = ggml_backend_alloc_buffer(backend, size);
        if (!dev) {
            return false;
        }

        tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, size);
        if (!tensor || ggml_backend_tensor_alloc(dev, tensor, ggml_backend_buffer_get_base(dev)) != GGML_STATUS_SUCCESS) {
            return false;
        }

        ggml_backend_buffer_type_t hbuft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
        host = hbuft ? ggml_backend_buft_alloc_buffer(hbuft, size) : nullptr;

        return host != nullptr;
    }

    void free() {
        if (host)    { ggml_backend_buffer_free(host); }
        if (dev)     { ggml_backend_buffer_free(dev); }
        if (ctx)     { ggml_free(ctx); }
        if (backend) { ggml_backend_free(backend); }
    }

    // upload, then read back through the async route, then compare
    bool round_trip(const std::vector<uint8_t> & src, void * dst, size_t offset, size_t nbytes, bool async_upload) {
        if (async_upload) {
            ggml_backend_tensor_set_async(backend, tensor, src.data(), 0, src.size());
        } else {
            ggml_backend_tensor_set(tensor, src.data(), 0, src.size());
        }
        ggml_backend_tensor_get_async(backend, tensor, dst, offset, nbytes);
        ggml_backend_synchronize(backend);

        return std::memcmp(dst, src.data() + offset, nbytes) == 0;
    }
};

void test_readback(testing & t, device & d) {
    const size_t whole = d.size;

    t.test("pinned destination, whole buffer", [&d, whole](testing & t) {
        const std::vector<uint8_t> src = pattern(whole, 0x12345678u);
        t.assert_true("bytes differ", d.round_trip(src, ggml_backend_buffer_get_base(d.host), 0, whole, false));
    });

    t.test("pinned destination, byte offset", [&d, whole](testing & t) {
        const std::vector<uint8_t> src = pattern(whole, 0x23456789u);
        t.assert_true("bytes differ", d.round_trip(src, ggml_backend_buffer_get_base(d.host), 1, whole - 1, false));
    });

    // the readback burst moves 3 MiB pieces; an odd size has to keep its tail
    t.test("pinned destination, size with an odd tail", [&d, whole](testing & t) {
        const size_t    nbytes = mib(3) + 4093;
        const std::vector<uint8_t> src = pattern(whole, 0x3456789au);
        t.assert_true("bytes differ", d.round_trip(src, ggml_backend_buffer_get_base(d.host), 0, nbytes, false));
    });

    // a pageable destination is not served by the kernel path, it has to fall to the DMA
    t.test("pageable destination", [&d](testing & t) {
        const size_t    nbytes = mib(3);
        std::vector<uint8_t> dst(nbytes);
        const std::vector<uint8_t> src = pattern(d.size, 0x456789abu);
        t.assert_true("bytes differ", d.round_trip(src, dst.data(), 0, nbytes, false));
    });

    // reads below the copy kernel's minimum take the DMA on both runtimes
    t.test("small read", [&d](testing & t) {
        const size_t    nbytes = 4096;
        const std::vector<uint8_t> src = pattern(d.size, 0x56789abcu);
        t.assert_true("bytes differ", d.round_trip(src, ggml_backend_buffer_get_base(d.host), 0, nbytes, false));
    });

    // the read is queued straight after an upload on the same stream, no sync between them
    t.test("order against a queued upload", [&d, whole](testing & t) {
        const std::vector<uint8_t> src = pattern(whole, 0x6789abcdu);
        t.assert_true("bytes differ", d.round_trip(src, ggml_backend_buffer_get_base(d.host), 0, whole, true));
    });

    // the shape of the prompt-end burst: many reads queued back to back, one sync at the end
    t.test("queued burst of reads", [&d](testing & t) {
        const size_t piece = mib(3);
        const int    n     = 24;

        const std::vector<uint8_t> src = pattern(d.size, 0x789abcdef0u);
        ggml_backend_tensor_set(d.tensor, src.data(), 0, d.size);

        std::vector<std::vector<uint8_t>> dst(n, std::vector<uint8_t>(piece));
        for (int i = 0; i < n; ++i) {
            ggml_backend_tensor_get_async(d.backend, d.tensor, dst[i].data(), 0, piece);
        }
        ggml_backend_synchronize(d.backend);

        for (int i = 0; i < n; ++i) {
            if (std::memcmp(dst[i].data(), src.data(), piece) != 0) {
                t.assert_true("read " + std::to_string(i) + " of the burst differs", false);
                return;
            }
        }
        t.assert_true(n == 24);
    });
}

} // namespace

int main(int argc, char ** argv) {
    testing t;

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

#ifndef _WIN32
    const bool hrx = dlsym(RTLD_DEFAULT, "hipHRXSetDeviceEventSink") != nullptr;
#else
    const bool hrx = false;
#endif
    t.test("runtime", [hrx](testing & t) {
        // printed, not logged: the four-configuration sweep is only meaningful if the
        // route in play is visible in the output
        std::printf("hrx runtime: %s\n", hrx ? "yes" : "no");
        const char * knob = getenv("GGML_CUDA_HRX_GET_KERNEL");
        std::printf("GGML_CUDA_HRX_GET_KERNEL: %s\n", knob ? knob : "unset");
        std::fflush(stdout);
        t.assert_true(true);
    });

    t.test("readback", [](testing & t) {
        device d;
        if (!d.init(mib(4))) {
            t.skip("no GPU backend with a pinned host buffer");
            return;
        }
        test_readback(t, d);
        d.free();
    });

    return t.summary();
}
