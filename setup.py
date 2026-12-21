"""Ship the benchmark configuration with installed wheels."""
from pathlib import Path
from shutil import copy2

from setuptools import setup
from setuptools.command.build_py import build_py


class BuildWithConfig(build_py):
    def run(self):
        super().run()
        source = Path(__file__).parent / "config"
        target = Path(self.build_lib) / "dl_fault_analysis" / "benchmark_config"
        configs = sorted(source.rglob("*.yaml"))
        if source / "main-config.yaml" not in configs:
            raise RuntimeError("Missing benchmark configuration")
        stale = [p for p in target.rglob("*.yaml")
                 if not (source / p.relative_to(target)).is_file()]
        if stale:
            raise RuntimeError(f"Stale benchmark files in build tree: {stale}. Build in a clean tree.")
        for path in configs:
            dest = target / path.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            copy2(path, dest)


setup(cmdclass={"build_py": BuildWithConfig})
