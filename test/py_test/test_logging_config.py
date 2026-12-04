import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import dedent
import unittest


class LoggingConfigTest(unittest.TestCase):
    def run_python(self, script, *args):
        env = os.environ.copy()
        for name in ("LOG_LEVEL", "LOG_SYNC_MODE", "LOG_OUTPUT_PATH", "CUDA_RT_HOOK_AFTER_TORCH"):
            env.pop(name, None)
        result = subprocess.run(
            [sys.executable, "-c", dedent(script), *args], env=env,
            capture_output=True, text=True, timeout=20,
        )
        self.assertEqual(0, result.returncode, result.stderr + result.stdout)
        return result.stdout

    def test_startup_options_set_native_level_and_output_directory(self):
        with TemporaryDirectory() as root:
            log_dir = Path(root) / "runtime logs" / "rank:0"
            output = self.run_python("""
                import sys
                from pathlib import Path
                from cuda_rt_hook_bootstrap import configure_logging

                configure_logging(level="ERROR", sync=False, output_dir=Path(sys.argv[1]))
                import cuda_mock

                cuda_mock.log("python_metric", level=1)
                assert cuda_mock.backtrace_add_test(1, 2) == 3
            """, str(log_dir))
            self.assertNotIn("python_metric", output)
            log, = log_dir.glob("hook-*.log")
            self.assertIn("python_metric", log.read_text())
            self.assertNotIn("test frame", log.read_text())

    def test_runtime_level_updates_an_existing_log_thread(self):
        output = self.run_python("""
            import queue
            import threading
            from cuda_rt_hook_bootstrap import configure_logging

            configure_logging(modules={"PYTHON": "ERROR"}, sync=True)
            import cuda_mock

            requests = queue.Queue()
            completed = queue.Queue()

            def log_from_thread():
                for _ in range(3):
                    cuda_mock.log(requests.get(), level=0)
                    completed.put(True)

            def emit(message):
                requests.put(message)
                completed.get(timeout=5)

            worker = threading.Thread(target=log_from_thread)
            worker.start()
            emit("filtered_before_update")
            cuda_mock.set_log_level(cuda_mock.LOG_LEVEL.INFO, module="python")
            emit("enabled_by_update")
            cuda_mock.set_log_level(None, module="PYTHON")
            emit("filtered_after_reset")
            worker.join()

            try:
                configure_logging(sync=False)
            except RuntimeError:
                pass
            else:
                raise AssertionError("a late sink change must fail")
        """)
        self.assertNotIn("filtered_before_update", output)
        self.assertIn("enabled_by_update", output)
        self.assertNotIn("filtered_after_reset", output)
