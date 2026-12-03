"""Execute notebooks in place with the current interpreter as the kernel.

    python scripts/run_notebooks.py a.ipynb b.ipynb ...

Uses this Python (so the venv's packages) rather than a named Jupyter kernelspec, and runs
each notebook from its own folder so relative imports and paths behave as in Jupyter.
"""
import sys
from pathlib import Path

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient


def run(path):
    path = Path(path).resolve()
    nb = nbformat.read(path, as_version=4)
    km = KernelManager(kernel_cmd=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"])
    NotebookClient(nb, km=km, timeout=3600, resources={"metadata": {"path": str(path.parent)}}).execute()
    nbformat.write(nb, path)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(f"running {p} ...", flush=True)
        run(p)
    print("done")
