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

/// need gcc version > 9.0
/// #define BUILD_FEATURE(name) hook::FHookFeature(STR_TO_TYPE(#name), &name,
/// &origin_##name)

#define BUILD_FEATURE(name) hook::HookFeature(#name, &name, &origin_##name)

class XpuRuntimeApiHook : public hook::HookInstallerWrap<XpuRuntimeApiHook> {
   public:
    bool targetLib(const char* name) {
        return !adt::StringRef(name).contain("libxpurt.so") &&
               !adt::StringRef(name).contain("libcudart.so");
    }

    // need gcc version > 9.0
    hook::HookFeature symbols[17] = {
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
    };

    void onSuccess() { LOG(INFO) << "install " << curSymName() << " success"; }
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
    static auto install_wrap = std::make_shared<XpuRuntimeApiHook>();
    return install_wrap->buildInstaller();
}

void __runtimeapi_hook_initialize() {
    hook::install_hook(runtimeapi_hook_installer());
}

void dh_patch_runtime() { PatchRuntimeHook::instance()->install(); }
