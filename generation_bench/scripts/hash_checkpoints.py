"""Hash key checkpoint files for Experiment A freeze records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def main() -> None:
    root = Path(r"E:\models\ace-step\checkpoints")
    out = (
        Path(__file__).resolve().parents[1]
        / "outputs"
        / "smoke"
        / "checkpoint_hashes.json"
    )
    hashes: dict[str, dict[str, object]] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.stat().st_size <= 0:
            continue
        interesting = path.suffix.lower() in {
            ".safetensors",
            ".bin",
            ".pt",
            ".ckpt",
        } or path.name in {"config.json", "configuration.json"}
        if not interesting:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        rel = str(path.relative_to(root)).replace("\\", "/")
        hashes[rel] = {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print(f"wrote {len(hashes)} entries -> {out}")
    for key, value in hashes.items():
        size = int(value["bytes"])
        if size > 50_000_000 or key.endswith("config.json"):
            sha = str(value["sha256"])[:16]
            print(f"{key}: {sha}... ({size})")


if __name__ == "__main__":
    main()
