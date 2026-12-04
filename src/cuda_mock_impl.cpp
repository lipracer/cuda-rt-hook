
#include <Python.h>
// #include <pybind11/complex.h>
// #include <pybind11/functional.h>
// #include <pybind11/pybind11.h>
// #include <pybind11/stl.h>

#include <functional>
#include <iostream>
#include <memory>

#include "backtrace.h"
#include "cuda_mock.h"
#include "hook.h"
#include "logger/StringRef.h"
#include "logger/logger.h"
#include "xpu_mock.h"

// namespace nb = nanobind;
// using namespace nb::literals;

// NB_MODULE(cuda_mock_impl, m) {
//     m.def(
//         "add", [](int a, int b) { return a + b; }, "a"_a, "b"_a);
//     m.def("initialize", []() { dh_initialize(); });
//     m.def("internal_install_hook", [](const char* srcLib, const char*
//     targetLib,
//                                       const char* symbolName) {
//         dh_internal_install_hook(srcLib, targetLib, symbolName);
//     });
//     m.def("internal_install_hook",
//           [](const char* srcLib, const char* targetLib, const char*
//           symbolName,
//              const char* hookerLibPath, const char* hookerSymbolName) {
//               dh_internal_install_hook(srcLib, targetLib, symbolName,
//                                        hookerLibPath, hookerSymbolName);
//           });
//     m.def("xpu_initialize", []() { xpu_dh_initialize(); });
// }

std::vector<adt::StringRef> convert_arg_list_of_str(
    const HookString_t* list_of_str) {
    std::vector<adt::StringRef> result;
    if (list_of_str == nullptr) {
        MLOG(PYTHON, ERROR) << "impossible convert_arg_list_of_str";
        return result;
    }
    for (const HookString_t* str = list_of_str; *str != nullptr; ++str) {
        result.emplace_back(adt::StringRef(*str));
        MLOG(PYTHON, INFO) << "convert_arg_list_of_str convert "
                           << result.back() << "to cpp object";
    }
    return result;
}

extern "C" {

HOOK_API int backtrace_add_test(int lhs, int rhs) {
    trace::CallFrames frames;
    frames.CollectNative();
    frames.CollectPython();
    LOG(WARN) << "test frame:\n" << frames;
    return lhs + rhs;
}

HOOK_API void initialize() { dh_initialize(); }

HOOK_API void uninitialize() { dh_uninitialize(); };

HOOK_API void internal_install_hook(HookString_t srcLib, HookString_t targetLib,
                                    HookString_t symbolName,
                                    HookString_t hookerLibPath,
                                    HookString_t hookerSymbolName) {
    dh_internal_install_hook(srcLib, targetLib, symbolName, hookerLibPath,
                             hookerSymbolName);
}

HOOK_API void internal_install_hook_regex(HookString_t srcLib,
                                          HookString_t targetLib,
                                          HookString_t symbolName,
                                          HookString_t hookerLibPath,
                                          HookString_t hookerSymbolName) {
    dh_internal_install_hook_regex(srcLib, targetLib, symbolName, hookerLibPath,
                                   hookerSymbolName);
}

HOOK_API void xpu_initialize() {  // hooker = "profile"
    __runtimeapi_hook_initialize();
}

HOOK_API void cuda_initialize() {
    __runtimeapi_hook_initialize(RuntimeApiFamily::CUDA);
}

HOOK_API void xpu_only_initialize() {
    __runtimeapi_hook_initialize(RuntimeApiFamily::XPU);
}

HOOK_API void xpu_initialize_with_hooks(HookString_t targetLib,
                                        HookString_t hookerLibPath,
                                        const HookString_t* symbols,
                                        const HookString_t* replacementNames) {
    dh_runtimeapi_hook_initialize_with_hooks(targetLib, hookerLibPath, symbols,
                                             replacementNames);
}

HOOK_API void cuda_initialize_with_hooks(HookString_t targetLib,
                                         HookString_t hookerLibPath,
                                         const HookString_t* symbols,
                                         const HookString_t* replacementNames) {
    dh_cuda_runtimeapi_hook_initialize_with_hooks(targetLib, hookerLibPath,
                                                  symbols, replacementNames);
}

/*
    for print_hook
*/

HOOK_API void print_hook_initialize(const HookString_t* target_libs,
                                    const HookString_t* target_symbols) {
    std::vector<adt::StringRef> cpp_target_libs =
        convert_arg_list_of_str(target_libs);
    std::vector<adt::StringRef> cpp_target_symbols =
        convert_arg_list_of_str(target_symbols);
    __print_hook_initialize(cpp_target_libs, cpp_target_symbols);
}

HOOK_API void print_hook_start_capture() { __print_hook_start_capture(); }

HOOK_API void print_hook_end_capture(PyObject* py_instance) {
    auto cpp_string = __print_hook_end_capture();
    LOG(INFO) << "__print_hook_end_capture:" << cpp_string;
    // Always initialize threads at startup, like in Py_Initialize for
    // Cpython3.9 https://doc.pypy.org/en/latest/release-v7.3.14.html#id2
#ifndef PYPY_VERSION
    Py_Initialize();
#endif
    CHECK(Py_IsInitialized(), "python interpreter uninitialized");

    PyGILState_STATE gstate = PyGILState_Ensure();
    // https://stackoverflow.com/questions/1796510/accessing-a-python-traceback-from-the-c-api
    // PyThreadState* tstate = PyThreadState_GET();

    PyObject* py_method = PyObject_GetAttrString(py_instance, "end_callback");
    CHECK(py_method, "empty py_method");
    PyObject* py_value =
        PyTuple_Pack(1, PyUnicode_FromString(cpp_string.c_str()));
    CHECK(py_value, "empty py_value");
    PyObject_CallObject(py_method, py_value);
    PyGILState_Release(gstate);

    return;
}

HOOK_API void patch_runtime() { dh_patch_runtime(); }

HOOK_API bool call_python_method_bool(PyObject* py_instance, HookString_t name,
                                      HookString_t value) {
    // Always initialize threads at startup, like in Py_Initialize for
    // Cpython3.9 https://doc.pypy.org/en/latest/release-v7.3.14.html#id2
#ifndef PYPY_VERSION
    Py_Initialize();
#endif
    CHECK(Py_IsInitialized(), "python interpreter uninitialized");

    PyGILState_STATE gstate = PyGILState_Ensure();
    // https://stackoverflow.com/questions/1796510/accessing-a-python-traceback-from-the-c-api
    // PyThreadState* tstate = PyThreadState_GET();

    CHECK(py_instance, "py_method:{0} py_instance empty!", name);

    PyObject* py_method = PyObject_GetAttrString(py_instance, name);
    CHECK(py_method, "py_method:{0} empty!", name);

    PyObject* py_value = PyTuple_Pack(1, PyUnicode_FromString(value));
    CHECK(py_value, "py_method:{0} py_value empty!", name);

    PyObject* py_result = PyObject_CallObject(py_method, py_value);
    CHECK(py_result, "py_method:{0} py_result empty!", name);

    auto native_result = PyObject_IsTrue(py_result);

    PyGILState_Release(gstate);
    return native_result;
}

HOOK_API HookString_t call_python_method_string(PyObject* py_instance,
                                                HookString_t name,
                                                HookString_t value) {
    // Always initialize threads at startup, like in Py_Initialize for
    // Cpython3.9 https://doc.pypy.org/en/latest/release-v7.3.14.html#id2
#ifndef PYPY_VERSION
    Py_Initialize();
#endif
    CHECK(Py_IsInitialized(), "python interpreter uninitialized");

    PyGILState_STATE gstate = PyGILState_Ensure();
    // https://stackoverflow.com/questions/1796510/accessing-a-python-traceback-from-the-c-api
    // PyThreadState* tstate = PyThreadState_GET();

    CHECK(py_instance, "py_method:{0} py_instance empty!", name);

    PyObject* py_method = PyObject_GetAttrString(py_instance, name);
    CHECK(py_method, "py_method:{0} empty!", name);

    PyObject* py_value = PyTuple_Pack(1, PyUnicode_FromString(value));
    CHECK(py_value, "py_method:{0} py_value empty!", name);

    PyObject* py_result = PyObject_CallObject(py_method, py_value);
    CHECK(py_result, "py_method:{0} py_result empty!", name);

    PyObject* str_object = PyObject_Str(py_result);
    CHECK(str_object, "py_method:{0} PyObject_Str empty!", name);

    HookString_t native_string = PyUnicode_AsUTF8(str_object);
    CHECK(native_string, "py_method:{0} PyUnicode_AsUTF8 empty!", name);

    PyGILState_Release(gstate);
    return native_string;
}

HOOK_API void create_hook_installer(PyObject* py_instance, HookString_t lib) {
    auto is_target = [=](HookString_t name) {
        return call_python_method_bool(py_instance, "is_target_lib", name);
    };
    auto is_symbol = [=](HookString_t name) {
        return call_python_method_bool(py_instance, "is_target_symbol", name);
    };
    auto new_symbol = [=](HookString_t name) {
        return call_python_method_string(py_instance, "new_symbol_name", name);
    };
    dh_create_py_hook_installer(is_target, is_symbol, lib, new_symbol);
}

HOOK_API void py_log_info(HookString_t str) { MLOG(PYTHON, INFO) << str; }
HOOK_API void py_log_warn(HookString_t str) { MLOG(PYTHON, WARN) << str; }
HOOK_API void py_log_error(HookString_t str) { MLOG(PYTHON, ERROR) << str; }

HOOK_API int py_set_log_level(HookString_t level, HookString_t module) {
    return logger::LogStream::setProcessLogLevel(level, module) ? 0 : -1;
}

HOOK_API HookString_t py_build_version_str() {
    return get_build_python_string_version();
}
HOOK_API int py_build_version_int() { return get_build_python_int_version(); }

HOOK_API void any_hook_install() { dh_any_hook_install(); }
}
// namespace py = pybind11;

// struct DHPythonBindHook : public hook::HookInstallerWrap<DHPythonBindHook> {
//     DHPythonBindHook(
//         HookString_t lib,
//         const std::function<HookString_t(HookString_t name)>& newSymbol)
//         : newSymbol_(newSymbol) {
//         LOG(INFO) << "DHPythonBindHook new lib name:" << lib;
//         dynamic_obj_handle_ = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
//         if (!dynamic_obj_handle_) {
//             LOG(FATAL) << "can't open lib:" << lib;
//         }
//     }
//     bool targetLib(const char* name) { return false; }

//     bool targetSym(const char* name) { return true; }

//     void* newFuncPtr(const hook::OriginalInfo& info) {return nullptr;}
//     void onSuccess() {}

//     ~DHPythonBindHook() {
//         if (dynamic_obj_handle_) {
//             dlclose(dynamic_obj_handle_);
//         }
//     }

//    private:
//     std::function<HookString_t(HookString_t name)> newSymbol_;
//     void* dynamic_obj_handle_{nullptr};
// };

// PYBIND11_MODULE(my_module, m) {
//     py::class_<DHPythonBindHook>(m, "DHPythonBindHook")
//         .def(py::init<int>(HookString_t, const
//         std::function<HookString_t(HookString_t name)>&)) .def("install",
//         &DHPythonBindHook::install);
// }

// PYBIND11_MODULE(hooker, m) {
//     m.doc() = "pybind11 example plugin";  // optional module docstring

//     m.def("add", &add, "A function that adds two numbers");
// }
