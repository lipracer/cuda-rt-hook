"""Exercise the optional startup path in fresh Python interpreters."""

import os
from pathlib import Path
import shutil
import site
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


class WorkerBootstrapTest(unittest.TestCase):
    def test_startup_callback_is_opt_in_and_runs_after_torch_once(self):
        sources = Path(__file__).resolve().parents[2] / "src"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            installed = root / Path(site.getusersitepackages()).relative_to(site.getuserbase())
            installed.mkdir(parents=True)
            for name in ("cuda_rt_hook_bootstrap.py", "cuda_rt_hook_bootstrap.pth"):
                shutil.copy(sources / name, installed)
            (installed / "torch.py").write_text("ready = True\n")
            (installed / "worker_probe.py").write_text(
                "def start():\n"
                "    import torch\n"
                "    assert torch.ready\n"
                "    print('callback')\n"
                "def fail():\n"
                "    raise RuntimeError('probe error')\n"
            )
            env = os.environ.copy()
            for name in ("PYTHONPATH", "PYTHONNOUSERSITE", "CUDA_RT_HOOK_AFTER_TORCH"):
                env.pop(name, None)
            env["PYTHONUSERBASE"] = directory
            code = (
                "import sys; assert 'torch' not in sys.modules; "
                "import torch; import torch; assert torch.ready; print('workload')"
            )
            for callback, expected in (
                (None, "workload\n"),
                ("worker_probe:start", "callback\nworkload\n"),
                ("worker_probe:fail", "workload\n"),
            ):
                with self.subTest(callback=callback):
                    settings = {**env}
                    if callback:
                        settings["CUDA_RT_HOOK_AFTER_TORCH"] = callback
                    result = subprocess.run(
                        [sys.executable, "-c", code], cwd=root, env=settings,
                        capture_output=True, text=True, check=True, timeout=10,
                    )
                    self.assertEqual(expected, result.stdout)
                    if callback == "worker_probe:fail":
                        self.assertIn("post-Torch callback", result.stderr)
                        self.assertIn("probe error", result.stderr)


if __name__ == "__main__":
    unittest.main()
