"""Opt-in worker bootstrap, loaded by cuda_rt_hook_bootstrap.pth."""

import importlib
import os
import sys


CALLBACK_ENV = "CUDA_RT_HOOK_AFTER_TORCH"
_registered = False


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
