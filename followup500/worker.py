"""Use the original training and testing routines with isolated model/source bindings."""
from pathlib import Path
from unittest.mock import patch

from scale500 import runner
from .models import Model


def sources():
    result = ORIGINAL_SOURCES()
    for name in ("models.py", "worker.py"):
        path = Path(__file__).parent / name
        result[str(path.relative_to(runner.ROOT))] = runner.sha256(path)
    return result


ORIGINAL_SOURCES = runner.sources


if __name__ == "__main__":
    with patch.object(runner, "Model", Model), patch.object(runner, "sources", sources):
        runner.main()
