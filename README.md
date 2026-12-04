# cuda-rt-hook(cuda_mock)

[![PyPI Version](https://img.shields.io/pypi/v/cuda_mock.svg)](https://pypi.python.org/pypi/cuda_mock)

cuda-rt-hook（cuda_mock）是一个用于拦截CUDA/XPU Runtime接口(例如，`cudaMalloc`和`xpu_malloc`)调用的Python库，通过修改PLT(Procedure Linkage Table)来实现动态拦截，无需重新编译PyTorch、Paddle等复杂框架，安装后即可使用，在调用堆栈追踪、调用耗时统计以及Paddle/PyTorch训练和推理的精度调试和性能优化等场景下非常有用。

本项目的灵感来自于[plthook](https://github.com/kubo/plthook)项目，项目的初衷是通过拦截CUDA的Runtime调用转为调用mock函数，可以在没有CUDA和GPU环境的情况下运行和调试[triton](https://github.com/triton-lang/triton)等项目，因而项目取名cuda_mock。后续增加了多个功能，使得cuda_mock项目可以用于模型的调试和性能分析。

## 安装

### 直接安装(建议)
```bash
pip install cuda_mock
```

### 从源码构建
```bash
git clone --recursive https://github.com/lipracer/cuda-rt-hook
cd cuda-rt-hook

python setup.py sdist bdist_wheel
pip install dist/*.whl

# 或者:
# python setup.py install
```

## 快速开始

在模型的训练或推理入口加载调用方库后，按工作负载实际调用的 Runtime API 选择安装入口。以下分别以 Paddle XPU 和使用 CUDA Runtime 的 PyTorch 为例。

```python
import paddle
import cuda_mock; cuda_mock.xpu_only_initialize()
```
或者
```python
import torch
import cuda_mock; cuda_mock.cuda_initialize()
```

`cuda_initialize()` 只安装内置的 `cuda*` hook，`xpu_only_initialize()` 只安装内置的 `xpu_*` hook。需要同时抓两类时，用原有的 `xpu_initialize()` 或 `xpu_initialize_with_hooks()`，它们在同一次动态库扫描中处理两类符号。安装器先看符号前缀，再匹配对应的接口表。`TARGET_LIB_FILTER` 控制参与扫描的调用方范围。

根据实际的需求和场景设置cuda_mock的功能环境变量(参考[功能使用演示章节](#功能使用演示))，接着按照训练/推理脚本原有的执行方式运行脚本即可。

### 可选的 Python worker 自动启动

包含此功能的 wheel 会安装 `cuda_rt_hook_bootstrap.pth` 到 site-packages。给任务的启动环境设置
`CUDA_RT_HOOK_AFTER_TORCH=模块:函数` 后，每个启用该入口的 Python 解释器会在首次
成功导入 Torch 后调用一次该函数。默认不开启。回调可按角色和 rank 配置日志与调用方白名单，再安装 hook。

```bash
CUDA_RT_HOOK_AFTER_TORCH=cuda_mock:xpu_initialize \
    HOOK_ENABLE_TRACE=cudaMalloc=3 python run.py
```

需要多进程各自落盘时，由回调为本进程设置 `LOG_OUTPUT_PATH` 等选项，再首次导入
`cuda_mock`。框架在更晚时间才提供 rank 或加载目标动态库时，在 worker 就绪处显式
安装。已开启多线程或 CUDA 的父进程不适合用 fork 继承采集器，使用新 Python
解释器或框架提供的启动方式。

自动入口需要解释器处理 `.pth`，例如正常安装 wheel，或显式对解包目录调用 `site.addsitedir()`。只配置 `PYTHONPATH` 会让模块可导入。
子进程要在自己的环境里启用这个入口。回调失败时记录错误，Torch 的导入仍可继续。

### 动态库白名单和批量安装

在目标 Linux 容器中确认实际加载的调用方库。例如 PyTorch 工作负载可以先用相同的 Python 环境执行下列命令。自定义扩展也应在该进程中先导入，再检查映射。

```bash
python - <<'PY'
from pathlib import Path
import torch

paths = set()
for line in Path('/proc/self/maps').read_text().splitlines():
    fields = line.split(maxsplit=5)
    if len(fields) == 6 and fields[5].startswith('/') and '.so' in fields[5]:
        paths.add(fields[5])
print('\n'.join(sorted(paths)))
PY
```

把需要拦截的**调用方**路径写成 POSIX 基本正则，通过 `TARGET_LIB_FILTER` 在首次安装前传入。比如 `libtorch_cuda.so` 内部调用 `cudaMalloc` 时，应匹配 `libtorch_cuda.so`。如果需要 `libnccl.so` 内部发起的 Runtime 调用，则将其作为调用方加入白名单。过滤在解析动态库 ELF 表前执行。未设置变量时，库扫描当前已加载的对象。

```bash
TARGET_LIB_FILTER='/lib\(c10_cuda\|torch_cuda\|torch_python\)[.]so$' python run.py
```

用 `cuda_initialize_with_hooks()` 可以同时安装内置 CUDA Runtime hook 和同一个扩展里的多个替换符号。内置符号按 CUDA 前缀筛选，扩展按显式传入的符号名匹配。下例在一次遍历中处理所有目标符号。调用方正则同时受 `TARGET_LIB_FILTER` 约束。动态库需在安装前加载。

```python
import torch
import cuda_mock

cuda_mock.cuda_initialize_with_hooks(
    r'/lib\(c10_cuda\|torch_cuda\|torch_python\)[.]so$',
    '/path/to/libtrace_wrappers.so',
    {'cudaMemcpyAsync': 'trace_cudaMemcpyAsync',
     'cudaDeviceSynchronize': 'trace_cudaDeviceSynchronize'},
)
```

扩展可以导出 `__origin_<原符号名>` 槽位，供 wrapper 转发原调用。收窄白名单后，用同一工作负载和全量扫描对比 API 命中及调用次数。全量扫描时可以设置 `LOG_LEVEL=WARN,PROFILE=INFO`，从退出日志的 `library name` 小节确认遗漏的调用方。例如，有些工作负载会经由 `libcublas.so` 内部调用 `cudaFree`。


## 功能使用演示

目前，支持以下功能的Runtime接口有:
- xpu_malloc
- xpu_free
- xpu_current_device
- xpu_set_device
- xpu_wait
- xpu_memcpy
- xpu_launch_async
- xpu_stream_create
- xpu_stream_destroy
- cudaMalloc
- cudaFree
- cudaMemcpy
- cudaSetDevice
- cudaGetDevice
- cudaIpcGetMemHandle
- cudaIpcOpenMemHandle
- cudaIpcCloseMemHandle

需要采集显存 IPC 时，在导出和导入进程各自加载调用方动态库后初始化 hook，
并设置 `HOOK_ENABLE_TRACE='cudaIpcGetMemHandle=3,cudaIpcOpenMemHandle=3,cudaIpcCloseMemHandle=3'`。
日志包含入参、调用栈和返回码。导出成功时记录 handle 的指纹，打开时记录同样的
输入指纹，打开成功时还会记录当前进程中的设备指针。可以用 handle 指纹关联同一轮
采集里的导出和打开，再用导入进程内的设备指针关联关闭。

新版内置 Runtime hook 也覆盖常用 stream、event、stream-ordered memory、
kernel launch 和 CUDA Graph 接口。将对应符号加入 `HOOK_ENABLE_TRACE`，
例如 `cudaStreamCreateWithFlags=3,cudaEventRecord=3,cudaMallocAsync=3,cudaLaunchKernel=3,cudaGraphLaunch=3`。
这些接口的 trace 包含入参、调用栈和返回码。成功创建的 stream、event、graph、
graph exec 以及异步分配的指针可在返回日志中读取。
`cudaLaunchKernel` 系列记录 grid、block、动态共享内存大小、stream 和参数数组地址。
`cudaLaunchKernelExC` 记录 launch config 和参数数组地址。

具体的支持情况请查阅[xpu_mock.cpp](https://github.com/lipracer/cuda-rt-hook/blob/main/lib/xpu_mock.cpp)的`XpuRuntimeApiHook`

### 功能1: 统计各个so库调用Runtime接口的次数和总耗时

```bash
LOG_LEVEL=PROFILE=INFO python run.py
```

在程序运行结束之后会显示:

![runtime_api_counts](docs/imgs/example/runtime_api_counts.jpg)


### 功能2: 打印`xpu_wait`的C++、C和Python调用堆栈

```bash
HOOK_ENABLE_TRACE="xpu_wait=1" python run.py
```

在程序运行结束之后会显示:

![backtrace](docs/imgs/example/backtrace.jpg)

### 功能3: 统计模型训练/推理过程中的峰值内存

```bash
LOG_LEVEL=WARN python run.py
```

在程序运行结束之后会显示:

![memory_peaks](docs/imgs/example/memory_peaks.jpg)

### 功能4：显示每次内存分配的信息

```bash
LOG_LEVEL=MEMORY=INFO python run.py
```

在程序运行过程中会显示:

![memory_allocation](docs/imgs/example/memory_allocation.jpg)

### 功能5: 打印Runtime接口的耗时

```bash 
LOG_SYNC_MODE=1 LOG_LEVEL=PROFILE=INFO python run.py
```

在程序运行过程中会显示:

![time_statistic](docs/imgs/example/time_statistic.jpg)

### 功能6：打印Runtime的参数

```bash
HOOK_ENABLE_TRACE=xpu_malloc=0b10 python run.py
HOOK_ENABLE_TRACE=xpu_malloc=0x2 python run.py
```

在程序运行过程中会显示:

![print_args](docs/imgs/example/print_args.jpg)

### 功能7: 收集CUDA算子调用堆栈
- 找到nvcc安装路径
`which nvcc`  
- 用我们的nvcc替换系统的nvcc（我们只是在编译选项加了`-g`）  
`mv /usr/local/bin/nvcc /usr/local/bin/nvcc_b`  
`chmod 777 tools/nvcc`  
`cp tools/nvcc /usr/local/bin/nvcc`
- 构建并且安装pytorch
- 构建并且安装cuda_mock
- 注意要在import torch之后import cuda_mock
- 开始跑你的训练脚本
- 我们将会把堆栈打印到控制台

## 环境变量

| 环境变量 | 默认值 | 简短说明 |
| - | - | - |
| LOG_LEVEL         | WARN                            | 设置全局和各个日志模块的日志级别  |
| HOOK_ENABLE_TRACE | 全部接口默认值为0（关闭backtrace）  | 是否开启backtrace或参数打印     |
| LOG_OUTPUT_PATH   | ""                              | 是否将日志重定向到文件          |
| LOG_SYNC_MODE     | 0                               | 是否使用同步日志输出            |

### LOG_LEVEL
- **用法示例**: `export LOG_LEVEL=WARN,TRACE=INFO`
- **可选值**: 
  - 日志级别: INFO, WARN, ERROR, FATAL
  - 日志模块: PROFILE, TRACE, HOOK, PYTHON, MEMORY
- **默认值**: 
  - 全局日志级别: WARN
  - 各个日志模块的默认日志级别: WARN
- **说明**: 设置全局和各个日志模块的日志级别

### 从 Python 设置日志

在进程首次加载 `cuda_mock` 前，通过启动接口设置日志级别、模块过滤、同步模式和输出目录。日志文件按进程生成。

```python
from cuda_rt_hook_bootstrap import configure_logging

configure_logging(
    level="WARN",
    modules={"PROFILE": "INFO", "TRACE": "WARN"},
    sync=False,
    output_dir="/tmp/runtime-logs",
)

import torch
import cuda_mock

cuda_mock.cuda_initialize()
```

同步模式写入标准输出。需要落盘时使用 `sync=False`。传入 `level` 或 `modules` 会替换 `LOG_LEVEL`，未指定的级别默认为 `WARN`。

导入后可用 `cuda_mock.set_log_level("INFO", module="PROFILE")` 动态调整当前进程所有线程。省略 `module` 时设置无模块标签的日志级别，传入 `None` 恢复相应的启动级别。每个 worker 进程独立配置。

### HOOK_ENABLE_TRACE
- **用法示例**: `export HOOK_ENABLE_TRACE='xpu_memcpy=1,xpu_set_device=0,xpu_wait=0x1'`
- **可选值**: xpu_malloc, xpu_free, xpu_wait, xpu_memcpy, xpu_set_device, xpu_current_device, xpu_launch_async
- **默认值**: 所有接口的默认值均为0，即所有接口默认关闭backtrace
- **说明**: 是否开启backtrace和参数打印

`HOOK_ENABLE_TRACE`可接收十进制、二进制和十六进制的数字，不同的位作为不同的开关

| Bit | 开关说明 |
| - | - |
| 0 | 是否开启backtrace |
| 1 | 是否开启参数打印 |

### LOG_OUTPUT_PATH
- **用法示例**: `export LOG_OUTPUT_PATH='/tmp/'`
- **可选值**: 日志输出文件夹
- **默认值**: ""
- **说明**: 是否将日志重定向到文件, 默认是输出到标准输出

### LOG_SYNC_MODE
- **用法示例**: `export LOG_SYNC_MODE=1`
- **可选值**: 0 或 1
- **默认值**: 0
- **说明**: 是否使用同步日志输出，同步日志输出可能会影响主线程的执行时间，但可以使CUDA_MOCK输出的日志与其它日志系统输出保序

## 高级功能

### 注意
hook函数要与被替换函数类型要保持一致，但是函数名字（特别指mangle后的名字）不能一样，否则会替换失败，或者无限递归调用，暂时未定位！

### 实现自定义hook函数  
实现自定义hook installer例子:

```python
class PythonHookInstaller(cuda_mock.HookInstaller):
    def is_target_lib(self, name):
        return name.find("libcuda_mock_impl.so") != -1
    def is_target_symbol(self, name):
        return name.find("malloc") != -1
lib = cuda_mock.dynamic_obj(cpp_code, True).appen_compile_opts('-g').compile().get_lib()
installer = PythonHookInstaller(lib)
```

- 实现hook回调接口 `PythonHookInstaller`  
- 构造函数需要传入自定义hook函数的库路径（绝对路径 并且 传入库中必须存在与要替换的函数名字以及类型一致的函数 在hook发生过程中，将会把原函数的地址写入以`__origin_`为开头目标`symbol`接口的变量中，方便用户拿到原始函数地址 参考:`test/py_test/test_import_mock.py:15`处定义）
- `is_target_lib` 是否是要hook的目标函数被调用的library
- `is_target_symbol` 是否是要hook的目标函数名字（上面接口返回True才回调到这个接口）
- `new_symbol_name` 构造函数中传入共享库中的新的用于替换的函数名字，参数`name`：当前准备替换的函数名字
- `dynamic_obj` 可以运行时编译c++ code，支持引用所有模块：`logger`、`statistics`

## 贡献代码

### 调试编译

```bash
# 编译
cmake -S . -B build -DCMAKE_INSTALL_PREFIX=`$pwd/`build -DENABLE_BUILD_WITH_GTEST=ON -GNinja
cmake --build build

# 运行单测
cd build
ctest -R
```
