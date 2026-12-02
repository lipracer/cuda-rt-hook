#include "xpu_mock.h"

#include <Python.h>
#include <dlfcn.h>  // dladdr
#include <execinfo.h>
#include <frameobject.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <map>
#include <mutex>
#include <sstream>
#include <vector>

#include "backtrace.h"
#include "elf_parser.h"
#include "hook.h"
#include "hooks/print_hook.h"
#include "logger/StringRef.h"
#include "logger/logger.h"
#include "statistic.h"
#include "support.h"

// NB: don't use same name with original function, this will result in the
// replacement not taking effect

#define DEF_FUNCTION_IMPL(name, RetT, ...) \
    typedef RetT (*name##_t)(__VA_ARGS__); \
    name##_t origin_##name = nullptr;      \
    RetT name(__VA_ARGS__)

#define DEF_FUNCTION_INT(name, ...) DEF_FUNCTION_IMPL(name, int, __VA_ARGS__)

#define DEF_FUNCTION_VOID(name, ...) DEF_FUNCTION_IMPL(name, void, __VA_ARGS__)

namespace {

//-------------------------- xpu api --------------------------//

DEF_FUNCTION_INT(xpu_current_device, int* devid) {
    return origin_xpu_current_device(devid);
}

DEF_FUNCTION_INT(xpu_malloc, void** pdevptr, uint64_t size, int kind) {
    int r = 0;
    int devId = 0;

    CHECK(origin_xpu_current_device, "xpu_current_device not binded");
    r = origin_xpu_current_device(&devId);
    if (r != 0) {
        return r;
    }

    r = origin_xpu_malloc(pdevptr, size, kind);
    if (r != 0) {
        LOG(WARN) << "xpu malloc device memory failed!\n"
                  << hook::MemoryStatisticCollection::instance();
        return r;
    }

    hook::MemoryStatisticCollection::instance().record_alloc(
        hook::HookRuntimeContext::instance().curLibName(), devId, *pdevptr,
        size, kind);

    return r;
}

DEF_FUNCTION_INT(xpu_free, void* devptr) {
    int r = 0;
    int devId = 0;

    CHECK(origin_xpu_current_device, "xpu_current_device not binded");
    r = origin_xpu_current_device(&devId);
    if (r != 0) {
        return r;
    }

    r = origin_xpu_free(devptr);

    hook::MemoryStatisticCollection::instance().record_free(
        hook::HookRuntimeContext::instance().curLibName(), devId, devptr);

    return r;
}

DEF_FUNCTION_INT(xpu_wait, void* stream) { return origin_xpu_wait(stream); }

DEF_FUNCTION_INT(xpu_memcpy, void* dst, const void* src, uint64_t size,
                 int kind) {
    return origin_xpu_memcpy(dst, src, size, kind);
}

DEF_FUNCTION_INT(xpu_set_device, int devid) {
    return origin_xpu_set_device(devid);
}

DEF_FUNCTION_INT(xpu_launch_async, void* func) {
    return origin_xpu_launch_async(func);
}

std::string launch_args_parser(void* func) {
    auto libName = hook::HookRuntimeContext::instance().curLibName();
    return hook::getSymbolTable(libName)->lookUpSymbol(func);
}

DEF_FUNCTION_INT(xpu_stream_create, void** pstream) {
    return origin_xpu_stream_create(pstream);
}

DEF_FUNCTION_INT(xpu_stream_destroy, void* stream) {
    return origin_xpu_stream_destroy(stream);
}

//-------------------------- cuda api --------------------------//

DEF_FUNCTION_INT(cudaSetDevice, int device) {
    return origin_cudaSetDevice(device);
}

DEF_FUNCTION_INT(cudaGetDevice, int* device) {
    return origin_cudaGetDevice(device);
}

// Resolve from the original allocator's DSO (or its dependency scope if
// the original slot is lazy). This does not depend on a patched get-device
// slot.
cudaGetDevice_t find_cuda_get_device(void* allocator) {
    Dl_info info{};
    if (!dladdr(allocator, &info) || !info.dli_fname) {
        return nullptr;
    }
    void* provider = dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
    if (!provider) {
        return nullptr;
    }
    auto get_device =
        reinterpret_cast<cudaGetDevice_t>(dlsym(provider, "cudaGetDevice"));
    dlclose(provider);
    return get_device;
}

std::atomic<cudaGetDevice_t> malloc_get_device{nullptr};
std::atomic<cudaGetDevice_t> free_get_device{nullptr};

DEF_FUNCTION_INT(cudaMalloc, void** devPtr, size_t size) {
    const int result = origin_cudaMalloc(devPtr, size);
    if (result != 0) {
        LOG(WARN) << "xpu cudaMalloc device memory failed!\n"
                  << hook::MemoryStatisticCollection::instance();
        return result;
    }

    int devId = 0;
    auto get_device = malloc_get_device.load();
    if (get_device && get_device(&devId) == 0) {
        hook::MemoryStatisticCollection::instance().record_alloc(
            hook::HookRuntimeContext::instance().curLibName(), devId, *devPtr,
            size, /*kind=GLOBAL_MEM*/ 0);
    }
    return result;
}

DEF_FUNCTION_INT(cudaFree, void* devPtr) {
    const int result = origin_cudaFree(devPtr);
    int devId = 0;
    auto get_device = free_get_device.load();
    if (result == 0 && get_device && get_device(&devId) == 0) {
        hook::MemoryStatisticCollection::instance().record_free(
            hook::HookRuntimeContext::instance().curLibName(), devId, devPtr);
    }
    return result;
}

DEF_FUNCTION_INT(cudaMemcpy, void* dst, const void* src, size_t count,
                 int kind) {
    return origin_cudaMemcpy(dst, src, count, kind);
}

// The CUDA Runtime C ABI uses a 64-byte opaque struct, including for the
// by-value input to cudaIpcOpenMemHandle. Keep the hook build CUDA-independent.
struct CudaIpcMemHandle {
    char bytes[64];
};

std::string ipc_fingerprint(const CudaIpcMemHandle& handle) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (unsigned char byte : handle.bytes) {
        hash ^= byte;
        hash *= UINT64_C(1099511628211);
    }
    std::ostringstream value;
    value << "fnv1a64-" << std::hex << std::setfill('0') << std::setw(16)
          << hash;
    return value.str();
}

std::string ipc_open_args(void** devPtr, CudaIpcMemHandle handle,
                          unsigned int flags) {
    std::ostringstream args;
    args << "arg0:" << devPtr << "(void**) arg1:" << ipc_fingerprint(handle)
         << "(cudaIpcMemHandle_t) arg2:" << flags << "(unsigned int)";
    return args.str();
}

std::string ipc_get_args(CudaIpcMemHandle* handle, void* devPtr) {
    std::ostringstream args;
    args << "arg0:" << handle << "(cudaIpcMemHandle_t*) arg1:" << devPtr
         << "(void*)";
    return args.str();
}

DEF_FUNCTION_INT(cudaIpcGetMemHandle, CudaIpcMemHandle* handle, void* devPtr) {
    const int result = origin_cudaIpcGetMemHandle(handle, devPtr);
    if (enable_log_backtrace("cudaIpcGetMemHandle") & 0b10) {
        std::ostringstream exit;
        exit << "cudaIpcGetMemHandle returned " << result;
        if (result == 0 && handle) {
            exit << " out0:" << ipc_fingerprint(*handle)
                 << "(cudaIpcMemHandle_t)";
        }
        MLOG(TRACE, WARN) << exit.str();
    }
    return result;
}

DEF_FUNCTION_INT(cudaIpcOpenMemHandle, void** devPtr, CudaIpcMemHandle handle,
                 unsigned int flags) {
    const int result = origin_cudaIpcOpenMemHandle(devPtr, handle, flags);
    if (enable_log_backtrace("cudaIpcOpenMemHandle") & 0b10) {
        std::ostringstream exit;
        exit << "cudaIpcOpenMemHandle returned " << result;
        if (result == 0 && devPtr) {
            exit << " out0:" << *devPtr << "(void*)";
        }
        MLOG(TRACE, WARN) << exit.str();
    }
    return result;
}

DEF_FUNCTION_INT(cudaIpcCloseMemHandle, void* devPtr) {
    const int result = origin_cudaIpcCloseMemHandle(devPtr);
    if (enable_log_backtrace("cudaIpcCloseMemHandle") & 0b10) {
        MLOG(TRACE, WARN) << "cudaIpcCloseMemHandle returned " << result;
    }
    return result;
}

int trace_runtime_result(const char* api, int status) {
    if (enable_log_backtrace(api) & 0b10) {
        MLOG(TRACE, WARN) << api << " returned " << status;
    }
    return status;
}

template <typename T>
int trace_runtime_result(const char* api, int status, const T* output,
                         const char* type) {
    if (enable_log_backtrace(api) & 0b10) {
        std::ostringstream record;
        record << api << " returned " << status;
        if (status == 0 && output) {
            record << " out0:" << *output << '(' << type << ')';
        }
        MLOG(TRACE, WARN) << record.str();
    }
    return status;
}

#define TRACE_CUDA_API(name, declaration, arguments)                 \
    int(*origin_##name) declaration = nullptr;                       \
    int name declaration {                                           \
        return trace_runtime_result(#name, origin_##name arguments); \
    }

#define TRACE_CUDA_OUTPUT(name, declaration, arguments, output, type)       \
    int(*origin_##name) declaration = nullptr;                              \
    int name declaration {                                                  \
        return trace_runtime_result(#name, origin_##name arguments, output, \
                                    type);                                  \
    }

TRACE_CUDA_OUTPUT(cudaStreamCreate, (void** stream), (stream), stream,
                  "cudaStream_t")
TRACE_CUDA_OUTPUT(cudaStreamCreateWithFlags,
                  (void** stream, unsigned int flags), (stream, flags), stream,
                  "cudaStream_t")
TRACE_CUDA_OUTPUT(cudaStreamCreateWithPriority,
                  (void** stream, unsigned int flags, int priority),
                  (stream, flags, priority), stream, "cudaStream_t")
TRACE_CUDA_API(cudaStreamDestroy, (void* stream), (stream))
TRACE_CUDA_API(cudaStreamSynchronize, (void* stream), (stream))
TRACE_CUDA_API(cudaStreamQuery, (void* stream), (stream))
TRACE_CUDA_API(cudaStreamWaitEvent,
               (void* stream, void* event, unsigned int flags),
               (stream, event, flags))
TRACE_CUDA_API(cudaStreamBeginCapture, (void* stream, int mode), (stream, mode))
TRACE_CUDA_OUTPUT(cudaStreamEndCapture, (void* stream, void** graph),
                  (stream, graph), graph, "cudaGraph_t")
TRACE_CUDA_OUTPUT(cudaStreamIsCapturing, (void* stream, int* status),
                  (stream, status), status, "cudaStreamCaptureStatus")

TRACE_CUDA_OUTPUT(cudaEventCreate, (void** event), (event), event,
                  "cudaEvent_t")
TRACE_CUDA_OUTPUT(cudaEventCreateWithFlags, (void** event, unsigned int flags),
                  (event, flags), event, "cudaEvent_t")
TRACE_CUDA_API(cudaEventDestroy, (void* event), (event))
TRACE_CUDA_API(cudaEventRecord, (void* event, void* stream), (event, stream))
TRACE_CUDA_API(cudaEventRecordWithFlags,
               (void* event, void* stream, unsigned int flags),
               (event, stream, flags))
TRACE_CUDA_API(cudaEventSynchronize, (void* event), (event))
TRACE_CUDA_API(cudaEventQuery, (void* event), (event))
TRACE_CUDA_OUTPUT(cudaEventElapsedTime, (float* ms, void* start, void* end),
                  (ms, start, end), ms, "float")

TRACE_CUDA_OUTPUT(cudaMallocAsync, (void** ptr, size_t size, void* stream),
                  (ptr, size, stream), ptr, "void*")
TRACE_CUDA_OUTPUT(cudaMallocFromPoolAsync,
                  (void** ptr, size_t size, void* pool, void* stream),
                  (ptr, size, pool, stream), ptr, "void*")
TRACE_CUDA_API(cudaFreeAsync, (void* ptr, void* stream), (ptr, stream))
TRACE_CUDA_API(cudaMemsetAsync,
               (void* ptr, int value, size_t size, void* stream),
               (ptr, value, size, stream))

// The Runtime passes dim3 by value as three 32-bit unsigned integers.
struct CudaDim3 {
    unsigned int x, y, z;
};

static_assert(sizeof(CudaDim3) == 12);

std::string kernel_launch_args(const void* function, CudaDim3 grid,
                               CudaDim3 block, void** arguments,
                               size_t shared_memory, void* stream) {
    std::ostringstream record;
    record << "arg0:" << function << "(void const*) arg1:" << grid.x << 'x'
           << grid.y << 'x' << grid.z << "(dim3) arg2:" << block.x << 'x'
           << block.y << 'x' << block.z << "(dim3) arg3:" << arguments
           << "(void**) arg4:" << shared_memory << "(size_t) arg5:" << stream
           << "(cudaStream_t)";
    return record.str();
}

TRACE_CUDA_API(cudaLaunchKernel,
               (const void* function, CudaDim3 grid, CudaDim3 block,
                void** arguments, size_t shared_memory, void* stream),
               (function, grid, block, arguments, shared_memory, stream))
TRACE_CUDA_API(cudaLaunchKernel_ptsz,
               (const void* function, CudaDim3 grid, CudaDim3 block,
                void** arguments, size_t shared_memory, void* stream),
               (function, grid, block, arguments, shared_memory, stream))
TRACE_CUDA_API(cudaLaunchCooperativeKernel,
               (const void* function, CudaDim3 grid, CudaDim3 block,
                void** arguments, size_t shared_memory, void* stream),
               (function, grid, block, arguments, shared_memory, stream))
TRACE_CUDA_API(cudaLaunchKernelExC,
               (const void* config, const void* function, void** arguments),
               (config, function, arguments))

TRACE_CUDA_OUTPUT(cudaGraphCreate, (void** graph, unsigned int flags),
                  (graph, flags), graph, "cudaGraph_t")
TRACE_CUDA_API(cudaGraphDestroy, (void* graph), (graph))
TRACE_CUDA_OUTPUT(cudaGraphInstantiateWithFlags,
                  (void** exec, void* graph, unsigned long long flags),
                  (exec, graph, flags), exec, "cudaGraphExec_t")
TRACE_CUDA_OUTPUT(cudaGraphInstantiateWithParams,
                  (void** exec, void* graph, void* params),
                  (exec, graph, params), exec, "cudaGraphExec_t")
TRACE_CUDA_API(cudaGraphLaunch, (void* exec, void* stream), (exec, stream))
TRACE_CUDA_API(cudaGraphUpload, (void* exec, void* stream), (exec, stream))
TRACE_CUDA_API(cudaGraphExecDestroy, (void* exec), (exec))

#undef TRACE_CUDA_API
#undef TRACE_CUDA_OUTPUT

/// need gcc version > 9.0
/// #define BUILD_FEATURE(name) hook::FHookFeature(STR_TO_TYPE(#name), &name,
/// &origin_##name)

#define BUILD_FEATURE(name) hook::HookFeature(#name, &name, &origin_##name)

class RuntimeApiHook : public hook::HookInstallerWrap<RuntimeApiHook> {
   public:
    bool targetLib(const char* name) {
        return !adt::StringRef(name).contain("libxpurt.so") &&
               !adt::StringRef(name).contain("libcudart.so");
    }

    bool targetSym(const char* name,
                   RuntimeApiFamily family = RuntimeApiFamily::All) {
        if (family != RuntimeApiFamily::XPU &&
            std::strncmp(name, "cuda", 4) == 0) {
            feature_ = findFeature(cuda_symbols_, name);
        } else if (family != RuntimeApiFamily::CUDA &&
                   std::strncmp(name, "xpu_", 4) == 0) {
            feature_ = findFeature(xpu_symbols_, name);
        } else {
            return false;
        }
        symName = name;
        return feature_ && (!feature_->filter_ || feature_->filter_());
    }

    void* newFuncPtr(const hook::OriginalInfo& info) {
        *feature_->oldFunc = info.oldFuncPtr;
        if (feature_->getNewCallback_) {
            feature_->getNewCallback_(info);
        }
        return feature_->getNewFunc(info.libName);
    }

    void onSuccess() { LOG(INFO) << "install " << curSymName() << " success"; }

   private:
    template <size_t N>
    static hook::HookFeature* findFeature(hook::HookFeature (&features)[N],
                                          const char* name) {
        for (auto& feature : features) {
            if (feature.symName == name) {
                return &feature;
            }
        }
        return nullptr;
    }

    hook::HookFeature xpu_symbols_[9] = {
        BUILD_FEATURE(xpu_malloc),
        BUILD_FEATURE(xpu_free),
        BUILD_FEATURE(xpu_current_device),
        BUILD_FEATURE(xpu_set_device),
        BUILD_FEATURE(xpu_wait),
        BUILD_FEATURE(xpu_memcpy),
        BUILD_FEATURE(xpu_launch_async)
            .setGetNewCallback([](const hook::OriginalInfo& info) {
                hook::createSymbolTable(info.libName, info.baseHeadPtr);
            })
            .setArgsParser(&launch_args_parser),
        BUILD_FEATURE(xpu_stream_create),
        BUILD_FEATURE(xpu_stream_destroy),
    };

    hook::HookFeature cuda_symbols_[41] = {
        BUILD_FEATURE(cudaMalloc)
            .setGetNewCallback([](const hook::OriginalInfo& info) {
                malloc_get_device.store(find_cuda_get_device(info.oldFuncPtr));
            }),
        BUILD_FEATURE(cudaFree).setGetNewCallback(
            [](const hook::OriginalInfo& info) {
                free_get_device.store(find_cuda_get_device(info.oldFuncPtr));
            }),
        BUILD_FEATURE(cudaMemcpy),
        BUILD_FEATURE(cudaSetDevice),
        BUILD_FEATURE(cudaGetDevice),
        BUILD_FEATURE(cudaIpcGetMemHandle).setArgsParser(&ipc_get_args),
        BUILD_FEATURE(cudaIpcOpenMemHandle).setArgsParser(&ipc_open_args),
        BUILD_FEATURE(cudaIpcCloseMemHandle),
        BUILD_FEATURE(cudaStreamCreate),
        BUILD_FEATURE(cudaStreamCreateWithFlags),
        BUILD_FEATURE(cudaStreamCreateWithPriority),
        BUILD_FEATURE(cudaStreamDestroy),
        BUILD_FEATURE(cudaStreamSynchronize),
        BUILD_FEATURE(cudaStreamQuery),
        BUILD_FEATURE(cudaStreamWaitEvent),
        BUILD_FEATURE(cudaStreamBeginCapture),
        BUILD_FEATURE(cudaStreamEndCapture),
        BUILD_FEATURE(cudaStreamIsCapturing),
        BUILD_FEATURE(cudaEventCreate),
        BUILD_FEATURE(cudaEventCreateWithFlags),
        BUILD_FEATURE(cudaEventDestroy),
        BUILD_FEATURE(cudaEventRecord),
        BUILD_FEATURE(cudaEventRecordWithFlags),
        BUILD_FEATURE(cudaEventSynchronize),
        BUILD_FEATURE(cudaEventQuery),
        BUILD_FEATURE(cudaEventElapsedTime),
        BUILD_FEATURE(cudaMallocAsync),
        BUILD_FEATURE(cudaMallocFromPoolAsync),
        BUILD_FEATURE(cudaFreeAsync),
        BUILD_FEATURE(cudaMemsetAsync),
        BUILD_FEATURE(cudaLaunchKernel).setArgsParser(&kernel_launch_args),
        BUILD_FEATURE(cudaLaunchKernel_ptsz).setArgsParser(&kernel_launch_args),
        BUILD_FEATURE(cudaLaunchCooperativeKernel)
            .setArgsParser(&kernel_launch_args),
        BUILD_FEATURE(cudaLaunchKernelExC),
        BUILD_FEATURE(cudaGraphCreate),
        BUILD_FEATURE(cudaGraphDestroy),
        BUILD_FEATURE(cudaGraphInstantiateWithFlags),
        BUILD_FEATURE(cudaGraphInstantiateWithParams),
        BUILD_FEATURE(cudaGraphLaunch),
        BUILD_FEATURE(cudaGraphUpload),
        BUILD_FEATURE(cudaGraphExecDestroy),
    };

    hook::HookFeature* feature_{nullptr};
};

struct PatchRuntimeHook : public hook::HookInstallerWrap<PatchRuntimeHook> {
    static int unifySetDevice(int devId) {
        LOG(INFO) << "devId:" << devId;
        auto ret = PatchRuntimeHook::instance()->xpu_set_device_(devId);
        CHECK_EQ(ret, 0, "xpu_set_device fail with result:{}", ret);
        return PatchRuntimeHook::instance()->cuda_set_device_(devId);
    }

    using SetDevFuncType_t = decltype(&unifySetDevice);

    bool targetLib(const char* name) {
        return !adt::StringRef(name).contain("libcudart.so") &&
               !adt::StringRef(name).contain("libxpurt.so");
    }

    bool targetSym(const char* name) {
        return adt::StringRef(name) == "cudaSetDevice" ||
               adt::StringRef(name) == "xpu_set_device";
    }

    void* newFuncPtr(const hook::OriginalInfo& info) {
        if (adt::StringRef(curSymName()) == "xpu_set_device") {
            xpu_set_device_ =
                reinterpret_cast<SetDevFuncType_t>(info.oldFuncPtr);
            return reinterpret_cast<void*>(&unifySetDevice);
        }
        cuda_set_device_ = reinterpret_cast<SetDevFuncType_t>(info.oldFuncPtr);
        return reinterpret_cast<void*>(&unifySetDevice);
    }
    void onSuccess() {}

    static PatchRuntimeHook* instance() {
        static auto install_wrap = std::make_shared<PatchRuntimeHook>();
        return install_wrap.get();
    }

    SetDevFuncType_t cuda_set_device_{nullptr};
    SetDevFuncType_t xpu_set_device_{nullptr};
};

}  // namespace

hook::HookInstaller runtimeapi_hook_installer() {
    return runtimeapi_hook_installer(RuntimeApiFamily::All);
}

hook::HookInstaller runtimeapi_hook_installer(RuntimeApiFamily family) {
    static auto install_wrap = std::make_shared<RuntimeApiHook>();
    auto installer = install_wrap->buildInstaller();
    installer.isTargetSymbol = [family](const char* name) {
        return install_wrap->targetSym(name, family);
    };
    return installer;
}

void __runtimeapi_hook_initialize() {
    hook::install_hook(runtimeapi_hook_installer());
}

void __runtimeapi_hook_initialize(RuntimeApiFamily family) {
    hook::install_hook(runtimeapi_hook_installer(family));
}

void dh_patch_runtime() { PatchRuntimeHook::instance()->install(); }
