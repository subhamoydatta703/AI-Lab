"""Execute the submission notebook using the locally registered project kernel."""

import nbformat
from nbclient import NotebookClient

from common import ROOT


def main():
    path = ROOT / "notebooks" / "01_data_and_model.ipynb"
    nb = nbformat.read(path, as_version=4)
    NotebookClient(
        nb,
        timeout=180,
        kernel_name="heart-risk-classifier",
        resources={"metadata": {"path": str(path.parent)}},
    ).execute()
    nbformat.write(nb, path)
    print(f"Executed {path}")


if __name__ == "__main__":
    main()
