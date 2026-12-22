"""Verify the distributed results without writing files or running the solver."""

from pathlib import Path

from run_gate3c_ext import verify


def main():
    root = Path(__file__).resolve().parents[1] / "results"
    for name in ("gate1", "gate2", "gate3a", "gate3b", "gate3c", "phase6"):
        folder = root / name
        verify(folder)
        print(
            name,
            len((folder / "manifest.sha256").read_text().splitlines()),
            "files verified",
        )


if __name__ == "__main__":
    main()
