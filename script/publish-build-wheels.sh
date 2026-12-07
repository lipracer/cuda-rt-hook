#!/bin/bash

set -euo pipefail

abi="${1:?pass a manylinux Python ABI}"
python_bin="/opt/python/$abi/bin"
if [[ ! -x "$python_bin/python" ]]; then
    manylinux-interpreters ensure "$abi"
fi
export PATH="$python_bin:$PATH"
export PUBLISH_BUILD=1
export PYTHON_INCLUDE_DIR
export PYTHON_LIBRARY
PYTHON_INCLUDE_DIR="$(python -c "import sysconfig; print(sysconfig.get_path('include'))")"
PYTHON_LIBRARY="$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))")"

temp_dir="$(mktemp -d)"
trap 'rm -rf -- "$temp_dir"' EXIT
cd /io
mkdir -p dist
python -m pip install setuptools wheel
python -m pip wheel --no-build-isolation --no-deps . -w "$temp_dir"
auditwheel repair "$temp_dir"/*.whl --plat "$PLAT" -w dist

python -m venv "$temp_dir/venv"
verify_python="$temp_dir/venv/bin/python"
"$verify_python" -m pip install --no-index --no-deps /io/dist/*.whl

cd "$temp_dir"
printf 'loaded = True\nafter_import = False\n' > torch.py
cat > wheel_probe.py <<'PY'
import torch

def start():
    assert torch.loaded
    torch.after_import = True
PY
CUDA_RT_HOOK_AFTER_TORCH=wheel_probe:start "$verify_python" - <<'PY'
from importlib.metadata import distribution
from cuda_rt_hook_bootstrap import configure_logging

configure_logging(level="WARN", modules={"PROFILE": "INFO"}, sync=True)

import cuda_mock
import torch

dist = distribution("cuda-mock")
assert any(path.name == "cuda_rt_hook_bootstrap.pth" and dist.locate_file(path).is_file()
           for path in dist.files or ())
for name in ("cuda_initialize", "cuda_initialize_with_hooks"):
    assert callable(getattr(cuda_mock, name))
    assert callable(getattr(cuda_mock.cuda_mock_impl, name))
assert torch.after_import, "wheel .pth did not activate the callback after importing Torch"
cuda_mock.set_log_level("WARN", module="PROFILE")
cuda_mock.set_log_level(None, module="PROFILE")
assert cuda_mock.backtrace_add_test(2, 3) == 5, "native extension smoke test failed"
print("Verified cuda-mock", dist.version)
PY
