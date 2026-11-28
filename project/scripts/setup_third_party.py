"""Download the OFFICIAL model code and weights into DATA_ROOT/third_party and verify them.

Everything is pinned: repository commit + SHA-256 of every weight file. Running this
on another machine reproduces exactly the models used in the thesis.

    python scripts/setup_third_party.py            # all models
    python scripts/setup_third_party.py uvenet     # one model

Sizes: UVE-Net 34 MB (weights inside the repo), UnDIVE 80 MB, SlowTV 1.49 GB.
Licences: UVE-Net MIT; UnDIVE no licence file (academic use); SlowTV GPL-3.0 +
Commons Clause (no selling). See third_party/README in the docs.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from uwinspect.paths import THIRD_PARTY  # noqa: E402

MODELS = {
    "uvenet": {
        "repo": "https://github.com/yzbouc/UVEB", "commit": "a9c38b284aa9fca609b443c1857ecd8468ce7a7d",
        "files": {
            "repo/UVE-Net/pretrained/large_net_g.pth": "68114f50e48e400f9affbeaf6ad640745a2e7733bcd8c6b40821425e4e1c31bc",
            "repo/UVE-Net/pretrained/samll_net_g.pth": "aacaa9f6f3b9345c1b768f3f2c9e1896eb35fe62409091ef83d04b8a308f5c3b",
        },
    },
    "undive": {
        "repo": "https://github.com/suhas-srinath/undive", "commit": "7fac42cb01e5e40cc55470b56c4491162f80d9b9",
        "download": {"url": "https://drive.usercontent.google.com/download?id=1FP0wuYQX0t0of9gqDO_gyUiMK7UYXRG-&export=download&confirm=t",
                     "to": "weights/UnDIVE_weights.zip", "unzip_flat": True,
                     "sha256": "834fe9b0b561d424756dbd5948609a90063ebf4f9587ac56c0bd091b3b5c0ab3"},
        "files": {
            "weights/UnDIVE_100.pth": "a629132d6c2ef4d69309edaabbe86d3f148e61c7dc5d7c58ec1f82ae57859d7f",
            "weights/DDPM_100.pth": "9f88445975c5eb284c64bfcfa325088122010590eb7204da09177d009a7c54da",
        },
    },
    "slowtv": {
        "repo": "https://github.com/jspenmar/slowtv_monodepth", "commit": "4e3d663a143954b3c7650070643e0160b6c7871d",
        "download": {"url": "https://www.dropbox.com/s/o8j4wyhnhgvh4o7/kbr.ckpt?dl=1", "to": "weights/kbr.ckpt",
                     "sha256": "2190baabf951de7be36ee4c3038dac59325c60ef08870fee320431b778c80433"},
        "files": {"weights/kbr.ckpt": "2190baabf951de7be36ee4c3038dac59325c60ef08870fee320431b778c80433"},
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(*args: str) -> None:
    subprocess.run(["git", *args], check=True)


def setup(name: str, spec: dict) -> None:
    base = THIRD_PARTY / name
    repo = base / "repo"
    if not (repo / ".git").is_dir():
        print(f"[{name}] cloning {spec['repo']}")
        git("clone", spec["repo"], str(repo))
    git("-C", str(repo), "fetch", "--depth", "1", "origin", spec["commit"])
    git("-C", str(repo), "checkout", "--quiet", spec["commit"])
    dl = spec.get("download")
    if dl and not all((base / f).is_file() for f in spec["files"]):
        target = base / dl["to"]
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{name}] downloading {dl['url']}")
        urllib.request.urlretrieve(dl["url"], target)
        if sha256(target) != dl["sha256"]:
            raise SystemExit(f"[{name}] hash mismatch for {target}")
        if dl.get("unzip_flat"):
            with zipfile.ZipFile(target) as z:
                for info in z.infolist():
                    if not info.is_dir():
                        (target.parent / Path(info.filename).name).write_bytes(z.read(info))
    for rel, expected in spec["files"].items():
        got = sha256(base / rel)
        status = "OK" if got == expected else f"MISMATCH ({got})"
        print(f"[{name}] {rel}: {status}")
        if got != expected:
            raise SystemExit(1)


if __name__ == "__main__":
    for name in (sys.argv[1:] or MODELS):
        setup(name, MODELS[name])
    print(f"done -> {THIRD_PARTY}")
