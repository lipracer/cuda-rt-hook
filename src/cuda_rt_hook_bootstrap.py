"""Configure startup before loading CUDA Runtime hooks into the process."""

import importlib
import os
import sys


CALLBACK_ENV = "CUDA_RT_HOOK_AFTER_TORCH"
_registered = False
_LOG_LEVELS = {"INFO", "WARN", "ERROR", "FATAL"}
_LOG_MODULES = {"PROFILE", "TRACE", "HOOK", "PYTHON", "MEMORY", "DEBUG"}


def _log_name(value, choices, name):
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    result = value.strip().upper()
    if result not in choices:
        raise ValueError(f"Unknown {name} {value!r}. Expected one of {', '.join(sorted(choices))}")
    return result


def configure_logging(*, level=None, modules=None, sync=None, output_dir=None):
    """Set native logger startup options before importing cuda_mock.

    Supplying level or modules replaces LOG_LEVEL. The sync and output_dir
    options default to the environment. File output uses asynchronous mode.
    """
    if "cuda_mock" in sys.modules:
        raise RuntimeError("Configure logging before importing cuda_mock. "
                           "Use cuda_mock.set_log_level to change levels after import.")

    options = {}
    if level is not None or modules is not None:
        rules = [_log_name(level, _LOG_LEVELS, "log level")] if level is not None else []
        for module, threshold in (modules or {}).items():
            tag = _log_name(module, _LOG_MODULES, "log module")
            rules.append(f"{tag}={_log_name(threshold, _LOG_LEVELS, 'log level')}")
        options["LOG_LEVEL"] = ",".join(rules) or "WARN"

    if sync is not None:
        if not isinstance(sync, bool):
            raise TypeError("sync must be a bool")
        options["LOG_SYNC_MODE"] = "1" if sync else "0"
    if output_dir is not None:
        path = os.fsdecode(output_dir)
        if "\0" in path:
            raise ValueError("output_dir contains a null character")
        if path and options.get("LOG_SYNC_MODE", os.environ.get("LOG_SYNC_MODE")) == "1":
            raise ValueError("File logging requires sync=False")
        options["LOG_OUTPUT_PATH"] = path
    os.environ.update(options)


def _invoke(reference):
    module, _, name = reference.partition(":")
    try:
        getattr(importlib.import_module(module), name)()
    except Exception:
        import traceback

        print(f"cuda-rt-hook: post-Torch callback {reference!r} failed", file=sys.stderr)
        traceback.print_exc()


class _TorchLoader:
    def __init__(self, loader, finder):
        self.loader = loader
        self.finder = finder

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def exec_module(self, module):
        self.loader.exec_module(module)
        if self.finder in sys.meta_path:
            sys.meta_path.remove(self.finder)
        if os.getpid() == self.finder.pid:
            _invoke(self.finder.reference)


class _TorchFinder:
    def __init__(self, reference):
        self.reference = reference
        self.pid = os.getpid()

    def find_spec(self, fullname, path=None, target=None):
        if fullname != "torch" or os.getpid() != self.pid:
            return None
        finders = tuple(sys.meta_path)
        if self not in finders:
            return None
        for finder in finders[finders.index(self) + 1:]:
            find = getattr(finder, "find_spec", None)
            spec = find(fullname, path, target) if find else None
            if spec is not None:
                if hasattr(spec.loader, "exec_module"):
                    spec.loader = _TorchLoader(spec.loader, self)
                return spec
        return None


def register_from_environment():
    """Register once, and run the callback after this interpreter imports Torch."""
    global _registered
    reference = os.environ.get(CALLBACK_ENV)
    if not reference or _registered:
        return
    module, sep, name = reference.partition(":")
    if not sep or not all(part.isidentifier() for part in module.split(".")) or not name.isidentifier():
        raise ValueError(f"{CALLBACK_ENV} expects module:function")
    _registered = True
    if "torch" in sys.modules:
        spec = getattr(sys.modules["torch"], "__spec__", None)
        if getattr(spec, "_initializing", False):
            raise RuntimeError(f"{CALLBACK_ENV} must be registered before Torch initialization")
        _invoke(reference)
    else:
        sys.meta_path.insert(0, _TorchFinder(reference))
