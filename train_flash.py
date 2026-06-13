#!/usr/bin/env python3
"""Run fabric YOLO model comparison on RunPod via Flash.

Roboflow-only pipeline (no baseline merge). Trains YOLOv5n, YOLOv5s, YOLOv8n.

  cp env.example .env
  bash scripts/pack_yolov5.sh
  bash scripts/flash_deploy.sh
  bash scripts/run_flash_train_compare.sh
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from runpod_flash import Endpoint, GpuType, PodTemplate

_REPO_DIR = Path(__file__).resolve().parent

# Flash does not ship .env to workers — pass secrets explicitly at deploy time.
_ENV_KEYS = (
    "ROBOFLOW_API_KEY",
    "ROBOFLOW_WORKSPACE",
    "ROBOFLOW_PROJECT",
    "ROBOFLOW_VERSION",
    "ROBOFLOW_FORMAT",
    "ROBOFLOW_FORMAT_V8",
    "DOWNLOAD_V8_DATASET",
    "DFAB_V8_DIR",
    "IMG_SIZE",
    "BATCH_SIZE",
    "EPOCHS",
    "PATIENCE",
    "RUN_NAME",
    "DEVICE",
    "WORKERS",
    "CACHE",
    "FAST_TRAIN",
    "WEIGHTS",
    "YOLO_MODEL",
    "HYP_FILE",
    "COS_LR",
    "IMAGE_WEIGHTS",
    "MERGE_VAL_FRACTION",
    "FINETUNE",
    "SKIP_ONNX",
    "ONNX_OPTIONAL",
    "ONNX_SIMPLIFY",
    "WORKER_STAY",
    "WORKER_EXIT_DELAY",
)


def _parse_dotenv(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip().strip('"').strip("'")
    return out


def _flash_env() -> dict[str, str]:
    file_env = _parse_dotenv(_REPO_DIR / ".env")
    out: dict[str, str] = {}
    for key in _ENV_KEYS:
        value = os.environ.get(key) or file_env.get(key, "")
        if value:
            out[key] = value
    return out


def _require_one_data_source(env: dict[str, str]) -> None:
    if env.get("ROBOFLOW_API_KEY") or env.get("DFAB_GDRIVE_FILE_ID"):
        return
    raise SystemExit(
        "Missing data source. Set ROBOFLOW_API_KEY or DFAB_GDRIVE_FILE_ID in .env "
        "before running train_flash.py (and before flash deploy so secrets reach the worker)."
    )


def _env_bool(key: str, config: dict | None = None, *, default: bool = False) -> bool:
    config = config or {}
    if key.lower() in config:
        return bool(config[key.lower()])
    value = os.environ.get(key, "").strip().lower()
    if not value:
        return default
    return value in ("1", "true", "yes", "on")


def _resolve_path(repo_dir: Path, raw: str) -> Path:
    path = Path(raw).expanduser()
    if path.is_file():
        return path.resolve()
    for base in (repo_dir, Path.cwd(), Path("/app")):
        candidate = (base / raw).resolve()
        if candidate.is_file():
            return candidate
    return path.resolve()


def _is_finetune_checkpoint(path: Path) -> bool:
    name = path.name.lower()
    return name in {"best.pt", "last.pt"} or "fabric" in str(path).lower()


def _resolve_weights(repo_dir: Path, data_root: Path, config: dict | None = None) -> Path:
    config = config or {}
    yolo_model = str(
        config.get("yolo_model") or os.environ.get("YOLO_MODEL", "yolov5n")
    ).strip()
    if not yolo_model.endswith(".pt"):
        yolo_model = f"{yolo_model}.pt"

    explicit = str(config.get("weights") or os.environ.get("WEIGHTS", "")).strip()
    candidates: list[Path] = []
    if explicit:
        candidates.append(_resolve_path(repo_dir, explicit))
    if _env_bool("FINETUNE", config):
        candidates.extend(
            [
                repo_dir / "models" / "best.pt",
                data_root / "weights" / "best.pt",
            ]
        )
    candidates.extend(
        [
            repo_dir / "models" / "best.pt",
            data_root / "weights" / "best.pt",
            repo_dir / "yolov5" / yolo_model,
        ]
    )

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            return candidate

    default = repo_dir / "yolov5" / yolo_model
    if default.is_file():
        return default
    return _resolve_path(repo_dir, explicit or f"yolov5/{yolo_model}")


def _resolve_hyp_file(repo_dir: Path, weights: Path, config: dict | None = None) -> Path:
    config = config or {}
    explicit = str(config.get("hyp_file") or os.environ.get("HYP_FILE", "")).strip()
    if explicit:
        path = _resolve_path(repo_dir, explicit)
        if not path.is_file():
            raise FileNotFoundError(f"HYP_FILE not found: {path}")
        return path

    finetune = _env_bool("FINETUNE", config) or _is_finetune_checkpoint(weights)
    name = "hyp.fabric-finetune.yaml" if finetune else "hyp.fabric-scratch.yaml"
    for base in (repo_dir / "data" / "hyps", repo_dir / "yolov5" / "data" / "hyps"):
        path = base / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing hyperparameter file: {name}")


def _ensure_pretrained(repo_dir: Path, weights: Path) -> None:
    if weights.is_file():
        return
    import torch

    model = weights.name
    url = f"https://github.com/ultralytics/yolov5/releases/download/v6.2/{model}"
    weights.parent.mkdir(parents=True, exist_ok=True)
    print(f"==> download {model}", flush=True)
    torch.hub.download_url_to_file(url, str(weights))


def _resolve_train_perf(
    config: dict | None = None,
    *,
    batch_size_default: int = 32,
    workers_default: int = 8,
) -> tuple[int, int, str | None, bool]:
    """Batch/workers/cache for RunPod — GPU idle + CPU pegged usually means raise batch, tune workers."""
    config = config or {}
    fast = _env_bool("FAST_TRAIN", config)
    cpu = max((os.cpu_count() or 8) - 1, 1)

    raw_batch = config.get("batch_size", os.environ.get("BATCH_SIZE", ""))
    if raw_batch in ("", None):
        batch_size = -1 if fast else batch_size_default
    else:
        batch_size = int(raw_batch)

    raw_workers = config.get("workers", os.environ.get("WORKERS", ""))
    if raw_workers in ("", None):
        workers = min(4, cpu) if fast else min(workers_default, cpu)
    else:
        workers = min(int(raw_workers), cpu)

    cache_raw = str(config.get("cache") or os.environ.get("CACHE", "ram")).strip().lower()
    cache: str | None
    if cache_raw in ("", "none", "0", "false", "off"):
        cache = None
    elif cache_raw in ("ram", "disk"):
        cache = cache_raw
    else:
        cache = "ram"

    image_weights = _env_bool("IMAGE_WEIGHTS", config) and not fast
    return batch_size, workers, cache, image_weights


def _build_train_args(
    *,
    py: str,
    repo_dir: Path,
    data_yaml: Path,
    weights: Path,
    hyp_file: Path,
    img_size: int,
    batch_size: int,
    epochs: int,
    patience: int,
    run_name: str,
    device: str,
    workers: int,
    cache: str | None,
    image_weights: bool,
    config: dict | None = None,
) -> list[str]:
    config = config or {}
    args = [
        py,
        str(repo_dir / "yolov5" / "train.py"),
        "--img",
        str(img_size),
        "--batch",
        str(batch_size),
        "--epochs",
        str(epochs),
        "--data",
        str(data_yaml),
        "--weights",
        str(weights),
        "--hyp",
        str(hyp_file),
        "--device",
        device,
        "--project",
        str(repo_dir / "yolov5" / "runs" / "train"),
        "--name",
        run_name,
        "--patience",
        str(patience),
        "--workers",
        str(workers),
    ]
    if cache:
        args.extend(["--cache", cache])
    if _env_bool("COS_LR", config):
        args.append("--cos-lr")
    if image_weights:
        args.append("--image-weights")
    return args


def _worker_exit(code: int, message: str) -> None:
    """Hard-exit the Flash worker (stops GPU billing immediately)."""
    import os

    print(message, flush=True)
    print(f"Worker exiting now (os._exit({code})).", flush=True)
    os._exit(code)


def _schedule_worker_exit(delay_secs: float, *, code: int = 0) -> None:
    """Exit after a short delay so Flash can return the job result to the client."""
    import threading

    def _exit_later() -> None:
        import time

        time.sleep(max(delay_secs, 0.0))
        _worker_exit(code, f"Job finished — stopping worker after {delay_secs}s grace period.")

    threading.Thread(target=_exit_later, daemon=True).start()


def _worker_fatal(exc: BaseException, step: str) -> None:
    """Terminate the worker immediately on failure (avoids idle GPU billing)."""
    import traceback

    print(f"\n=== TRAINING FAILED at step: {step} ===", flush=True)
    print(f"ERROR: {type(exc).__name__}: {exc}", flush=True)
    traceback.print_exception(type(exc), exc, exc.__traceback__)
    _worker_exit(1, "Training failed — stopping worker to save GPU cost.")


def _run_cmd(
    args: list[str],
    label: str,
    *,
    stream: bool = False,
    env: dict[str, str] | None = None,
) -> None:
    """Run a subprocess; stream=True prints stdout/stderr live (for long train jobs)."""
    import subprocess

    print(f"==> {label}", flush=True)
    cmd_env = (env or os.environ).copy()
    cmd_env.setdefault("PYTHONUNBUFFERED", "1")

    if stream:
        proc = subprocess.Popen(
            args,
            env=cmd_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        if proc.stdout:
            for line in proc.stdout:
                print(line, end="", flush=True)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"{label} failed (exit {rc})")
        return

    result = subprocess.run(args, env=cmd_env, capture_output=True, text=True)
    if result.stdout:
        print(result.stdout, flush=True)
    if result.stderr:
        print(result.stderr, flush=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"{label} failed (exit {result.returncode})\n"
            f"{result.stdout}\n{result.stderr}"
        )


def _ensure_onnx_export_deps(sys_executable: str) -> None:
    """Install ONNX export stack on worker (export.py needs onnx + onnxruntime)."""
    import subprocess

    print("==> pip install ONNX export dependencies", flush=True)
    subprocess.run(
        [
            sys_executable,
            "-m",
            "pip",
            "install",
            "-q",
            "onnx>=1.12.0,<1.18",
            "onnxruntime>=1.15.0",
            "onnx-simplifier>=0.4.1",
        ],
        check=True,
    )


def _export_onnx_best(
    *,
    py: str,
    repo_dir: Path,
    best_pt: Path,
    img_size: int,
    device: str,
    run_cmd,
    config: dict | None = None,
) -> Path | None:
    """Export best.pt to ONNX with retries (simplify often fails on workers)."""
    config = config or {}
    if _env_bool("SKIP_ONNX", config):
        print("SKIP_ONNX=1 — skipping ONNX export", flush=True)
        return None

    export_py = repo_dir / "yolov5" / "export.py"
    base = [
        py,
        str(export_py),
        "--weights",
        str(best_pt),
        "--include",
        "onnx",
        "--imgsz",
        str(img_size),
        "--device",
        device,
    ]

    attempts: list[tuple[str, list[str]]] = []
    if _env_bool("ONNX_SIMPLIFY", config, default=True):
        attempts.append(("onnx export (simplify)", [*base, "--simplify"]))
    attempts.extend(
        [
            ("onnx export (no simplify)", base.copy()),
            ("onnx export (opset 11)", [*base, "--opset", "11"]),
        ]
    )

    last_err: RuntimeError | None = None
    for label, args in attempts:
        try:
            run_cmd(args, label, stream=True)
            out = best_pt.with_suffix(".onnx")
            if out.is_file() and out.stat().st_size > 1000:
                print(f"ONNX export OK: {out} ({out.stat().st_size // 1024} KB)", flush=True)
                return out
            last_err = RuntimeError(f"{label} produced missing or empty {out}")
        except RuntimeError as exc:
            last_err = exc
            print(f"{label} failed — trying next method...", flush=True)

    if _env_bool("ONNX_OPTIONAL", config):
        print(
            "ONNX export failed but ONNX_OPTIONAL=1 — keeping best.pt only "
            "(job succeeds, no ONNX file).",
            flush=True,
        )
        return None

    raise RuntimeError(
        f"ONNX export failed after {len(attempts)} attempts. Last error:\n{last_err}"
    )


# 4 h client/server timeout — training often takes 1.5–3 h on a 4090.
_TRAIN_TIMEOUT_MS = 4 * 60 * 60 * 1000

_FLASH_ENV = _flash_env()

# Bump when changing worker logic — confirm this string appears in RunPod logs after deploy.
TRAIN_FLASH_BUILD = "20260613g"

# yolov5 uses np.trapz (removed in numpy 2.0). Pin last 1.x — RunPod image ships numpy 2.x.
_NUMPY_PIN = "numpy==1.26.4"

# Match preinstalled torch on RunPod GPU images (do not pip-install torch in bulk deps).
_TORCHVISION_BY_TORCH_MINOR: dict[str, str] = {
    "2.10": "0.25.0",
    "2.9": "0.24.1",
    "2.8": "0.23.0",
    "2.7": "0.22.1",
    "2.6": "0.21.0",
    "2.5": "0.20.1",
    "2.4": "0.19.1",
    "2.3": "0.18.1",
    "2.2": "0.17.2",
    "2.1": "0.16.2",
    "2.0": "0.15.2",
    "1.13": "0.14.1",
}

_TRAIN_DEPS = [
    "gdown>=5.0.0",
    "roboflow>=1.1.0",
    "PyYAML>=6.0",
    "opencv-python-headless>=4.8.0",
    "pandas>=2.0",
    "matplotlib>=3.7",
    "seaborn>=0.13",
    "scipy>=1.10",
    "tqdm>=4.65",
    "tensorboard>=2.14",
    "thop>=0.1.1",
    "protobuf<=3.20.3",
    "ipython>=8.0",
    "Pillow>=10.0",
    "onnx>=1.12.0,<1.18",
    "onnxruntime>=1.15.0",
    "onnx-simplifier>=0.4.1",
    "polars>=0.20",
]

_TRAIN_DEPS_ULTRA = [
    "ultralytics>=8.3.0",
]


def _torch_minor_version(torch_version: str) -> str:
    base = torch_version.split("+", 1)[0]
    parts = base.split(".")
    if len(parts) < 2:
        return base
    return f"{parts[0]}.{parts[1]}"


def _pytorch_wheel_index(torch_version: str) -> str:
    if "+cpu" in torch_version:
        return "https://download.pytorch.org/whl/cpu"
    if "+cu" in torch_version:
        cuda_tag = torch_version.split("+cu", 1)[1].split("+", 1)[0]
        return f"https://download.pytorch.org/whl/cu{cuda_tag}"
    return "https://download.pytorch.org/whl/cu124"


def _torchvision_for_torch(torch_version: str) -> str:
    minor = _torch_minor_version(torch_version)
    if minor in _TORCHVISION_BY_TORCH_MINOR:
        return _TORCHVISION_BY_TORCH_MINOR[minor]
    major = int(minor.split(".", 1)[0])
    if major >= 2:
        return "0.20.1"
    raise RuntimeError(f"No torchvision mapping for torch {torch_version}")


def _py_run(sys_executable: str, code: str) -> str:
    """Run a short Python snippet in a fresh interpreter (safe after pip reinstalls)."""
    import subprocess

    result = subprocess.run(
        [sys_executable, "-c", code],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"python check failed (exit {result.returncode})\n"
            f"{result.stdout}\n{result.stderr}"
        )
    return result.stdout.strip()


def _ensure_numpy(sys_executable: str, *, label: str = "pin") -> str:
    """Force numpy 1.x on the worker (image defaults to 2.x; yolov5 needs trapz)."""
    import subprocess

    print(f"==> {label} {_NUMPY_PIN}", flush=True)
    subprocess.run(
        [
            sys_executable,
            "-m",
            "pip",
            "install",
            "-q",
            _NUMPY_PIN,
            "--force-reinstall",
            "--no-cache-dir",
            "--no-deps",
        ],
        check=True,
    )
    version = _py_run(sys_executable, "import numpy; print(numpy.__version__)")
    major = int(version.split(".", 1)[0])
    if major >= 2:
        raise RuntimeError(f"numpy downgrade failed, still on {version}")
    print(f"numpy {version}", flush=True)
    return version


_TORCH_STACK_CHECK = """
import torch
import torchvision
print(torch.__version__)
print(torchvision.__version__)
print(int(torch.cuda.is_available()))
"""


def _verify_torch_stack(sys_executable: str, *, require_cuda: bool = False) -> None:
    out = _py_run(sys_executable, _TORCH_STACK_CHECK)
    torch_version, tv_version, cuda_ok = out.splitlines()
    print(
        f"torch {torch_version} cuda={cuda_ok == '1'} torchvision {tv_version}",
        flush=True,
    )
    if require_cuda and cuda_ok != "1":
        raise RuntimeError(
            f"CUDA not available (torch {torch_version}). "
            "Worker GPU driver may be incompatible with the installed torch build."
        )


# cu124 wheels for RunPod Flash (py3.12). Try pairs in order until CUDA works.
_TORCH_CUDA124_INDEX = "https://download.pytorch.org/whl/cu124"
_TORCH_CUDA124_CANDIDATES: list[tuple[str, str]] = [
    ("2.4.1", "0.19.1"),
    ("2.5.1", "0.20.1"),
    ("2.6.0", "0.21.0"),
]


def _cuda_available(sys_executable: str) -> bool:
    try:
        out = _py_run(sys_executable, "import torch; print(int(torch.cuda.is_available()))")
        return out.strip() == "1"
    except RuntimeError:
        return False


def _install_torch_pair(sys_executable: str, torch_v: str, tv_v: str) -> None:
    import subprocess

    subprocess.run(
        [sys_executable, "-m", "pip", "uninstall", "-y", "torch", "torchvision"],
        check=False,
        capture_output=True,
    )
    subprocess.run(
        [
            sys_executable,
            "-m",
            "pip",
            "install",
            "-q",
            f"torch=={torch_v}",
            f"torchvision=={tv_v}",
            "--index-url",
            _TORCH_CUDA124_INDEX,
        ],
        check=True,
    )


def _ensure_torch_worker(sys_executable: str) -> None:
    """Install torch+torchvision cu124 on RunPod Flash (ignore broken cu130 preinstall)."""
    import subprocess

    print("==> Flash worker: always install torch+torchvision from cu124 index", flush=True)
    last_err: Exception | None = None
    for torch_v, tv_v in _TORCH_CUDA124_CANDIDATES:
        try:
            print(
                f"==> install torch {torch_v} + torchvision {tv_v} ({_TORCH_CUDA124_INDEX})",
                flush=True,
            )
            _install_torch_pair(sys_executable, torch_v, tv_v)
            _ensure_numpy(sys_executable, label="repin after torch install")
            _verify_torch_stack(sys_executable, require_cuda=True)
            return
        except (subprocess.CalledProcessError, RuntimeError) as exc:
            last_err = exc
            print(f"==> torch pair {torch_v}/{tv_v} failed: {exc}", flush=True)

    raise RuntimeError(
        f"Could not install CUDA torch on worker after {len(_TORCH_CUDA124_CANDIDATES)} attempts. "
        f"Last error: {last_err}"
    )


def _ensure_torchvision(sys_executable: str) -> None:
    """Deprecated — use _ensure_torch_worker."""
    _ensure_torch_worker(sys_executable)


def _ensure_torch_cuda(sys_executable: str) -> None:
    """Deprecated — use _ensure_torch_worker."""
    _ensure_torch_worker(sys_executable)


def _pin_torch_cuda124(sys_executable: str) -> None:
    """Deprecated — use _ensure_torch_worker."""
    _ensure_torch_worker(sys_executable)


@Endpoint(
    name="fabric-yolo-compare",
    gpu=GpuType.NVIDIA_GEFORCE_RTX_4090,
    workers=(0, 1),
    idle_timeout=5,
    execution_timeout_ms=_TRAIN_TIMEOUT_MS,
    dependencies=_TRAIN_DEPS,
    system_dependencies=["libgl1", "libglib2.0-0"],
    template=PodTemplate(containerDiskInGb=100),
    env=_FLASH_ENV,
    flashboot=False,
)
def train_fabric_yolo(config: dict | None = None):
    """Download data, train YOLOv5n, export ONNX. Runs entirely on the GPU worker."""
    config = config or {}
    try:
        summary = _train_fabric_yolo_body(config)
        print("\n=== TRAINING COMPLETE ===", flush=True)
        if not _env_bool("WORKER_STAY", config):
            delay = float(
                config.get("worker_exit_delay")
                or os.environ.get("WORKER_EXIT_DELAY", "5")
            )
            print(
                f"Worker will stop in {delay}s (set WORKER_STAY=1 to keep alive for debugging).",
                flush=True,
            )
            _schedule_worker_exit(delay, code=0)
        return summary
    except BaseException as exc:
        _worker_fatal(exc, "unhandled")


def _train_fabric_yolo_body(config: dict | None = None):
    """Inner training pipeline; errors must call _worker_fatal or propagate to wrapper."""
    import json
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    config = config or {}
    print(f"train_flash build {TRAIN_FLASH_BUILD}", flush=True)

    def _ensure_worker_deps() -> None:
        """Flash --exclude skips bundling; install on GPU worker before scripts/train."""
        _ensure_numpy(sys.executable, label="pin before deps")
        print("==> pip install worker dependencies", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *_TRAIN_DEPS],
            check=True,
        )
        _ensure_numpy(sys.executable, label="repin after deps")
        _ensure_torch_worker(sys.executable)
        print("==> pip install ultralytics (--no-deps, keep pinned torch)", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--no-deps", *_TRAIN_DEPS_ULTRA],
            check=True,
        )
        _ensure_numpy(sys.executable, label="final pin before train")

    def _apply_env(updates: dict[str, str]) -> None:
        for key, value in updates.items():
            os.environ[key] = value

    def _find_repo_dir() -> Path:
        for candidate in (
            Path.cwd(),
            Path(__file__).resolve().parent,
            Path("/app"),
        ):
            if (candidate / "train_flash.py").is_file() or (candidate / "scripts" / "setup.sh").is_file():
                return candidate
        raise FileNotFoundError("Could not locate fabric-yolo-train project root")

    def _ensure_yolov5(repo: Path) -> None:
        if (repo / "yolov5" / "train.py").is_file():
            return
        archive = repo / "yolov5.tgz"
        if not archive.is_file():
            legacy = repo / "yolov5.tar.gz"
            if legacy.is_file():
                archive = legacy
        if not archive.is_file():
            raise FileNotFoundError(
                f"Missing yolov5/train.py and {repo / 'yolov5.tgz'}. "
                "Run: bash scripts/pack_yolov5.sh && bash scripts/flash_deploy.sh"
            )
        import tarfile

        print(f"==> extract {archive.name}", flush=True)
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(repo, filter="data")

    repo_dir = _find_repo_dir()
    _ensure_yolov5(repo_dir)
    _ensure_worker_deps()
    volume = Path("/runpod-volume")
    data_root = volume / "fabric-yolo-data" if volume.is_dir() else Path("/tmp/fabric-data")
    data_root.mkdir(parents=True, exist_ok=True)

    dfab_dir = Path(os.environ.get("DFAB_DIR", str(data_root / "dfab-v5")))
    if not str(dfab_dir).startswith(str(data_root)):
        dfab_dir = data_root / "dfab-v5"
    dfab_v8_dir = Path(os.environ.get("DFAB_V8_DIR", str(data_root / "dfab-v8")))
    if not str(dfab_v8_dir).startswith(str(data_root)):
        dfab_v8_dir = data_root / "dfab-v8"
    exports_dir = data_root / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    img_size = int(config.get("img_size") or os.environ.get("IMG_SIZE", "320"))
    batch_size, workers, cache, image_weights = _resolve_train_perf(config)
    epochs = int(config.get("epochs") or os.environ.get("EPOCHS", "120"))
    patience = int(config.get("patience") or os.environ.get("PATIENCE", "50"))
    run_name = str(config.get("run_name") or os.environ.get("RUN_NAME", "fabric_yolov5n_320_compare"))
    device = str(config.get("device") or os.environ.get("DEVICE", "0"))

    env = os.environ.copy()
    env.update(
        {
            "DATA_ROOT": str(data_root),
            "DFAB_DIR": str(dfab_dir),
            "DFAB_V8_DIR": str(dfab_v8_dir),
            "REPO_DIR": str(repo_dir),
            "YOLOv5_AUTOINSTALL": "false",
            "PYTHON": sys.executable,
            "FLASH_WORKER": "1",
        }
    )
    _apply_env(env)

    scripts = repo_dir / "scripts"

    def _call_script_main(name: str) -> None:
        import importlib.util

        path = scripts / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing script: {path}")
        print(f"==> {name}", flush=True)
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        if not hasattr(module, "main"):
            raise AttributeError(f"{name} has no main()")
        module.main()

    def _download_baseline(baseline: Path, downloads: Path) -> None:
        import zipfile

        import gdown

        file_id = os.environ.get(
            "BASELINE_GDRIVE_FILE_ID", "1OggqpKzpdB6xQDRY3Uhq4nNQ8MMzWy9l"
        )
        downloads.mkdir(parents=True, exist_ok=True)
        archive = downloads / "baseline_dataset.zip"
        url = f"https://drive.google.com/uc?id={file_id}"
        print(f"Downloading baseline {url}", flush=True)
        gdown.download(url, output=str(archive), quiet=False)

        staging = downloads / "baseline_extract"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive, "r") as zf:
            zf.extractall(staging)

        root = staging
        if not (root / "train_normal").is_dir() and not (root / "eval_defect").is_dir():
            for child in root.iterdir():
                if child.is_dir() and (
                    (child / "train_normal").is_dir() or (child / "eval_defect").is_dir()
                ):
                    root = child
                    break

        baseline.mkdir(parents=True, exist_ok=True)
        for item in root.iterdir():
            target = baseline / item.name
            if target.exists():
                shutil.rmtree(target) if target.is_dir() else target.unlink()
            if item.is_dir():
                shutil.copytree(item, target)
            else:
                shutil.copy2(item, target)
        print(f"baseline_dataset ready at: {baseline}", flush=True)

    def _download_dfab_roboflow(dfab: Path) -> None:
        import importlib.util

        layout_path = repo_dir / "scripts" / "roboflow_yolo_layout.py"
        spec = importlib.util.spec_from_file_location("roboflow_yolo_layout", layout_path)
        layout = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(layout)

        api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("ROBOFLOW_API_KEY not set on worker")
        workspace = os.environ.get("ROBOFLOW_WORKSPACE", "personal-lczvh")
        project_name = os.environ.get("ROBOFLOW_PROJECT", "dfab")
        version = int(os.environ.get("ROBOFLOW_VERSION", "7"))
        staging = dfab.parent / "dfab-v7-roboflow-staging"
        print(f"==> download dfab-v7 (Roboflow {workspace}/{project_name} v{version})", flush=True)
        location = layout.download_roboflow_yolov5(
            api_key=api_key,
            workspace=workspace,
            project=project_name,
            version=version,
            staging=staging,
        )
        root = layout.resolve_yolo_dataset_root(
            location,
            extra_roots=[dfab.parent, Path.cwd(), Path("/app")],
        )
        layout.normalize_yolo_splits(root)
        if dfab.exists():
            shutil.rmtree(dfab)
        shutil.copytree(root, dfab)
        layout.normalize_yolo_splits(dfab)
        counts = layout.count_split_images(dfab)
        if counts.get("train", 0) == 0:
            raise FileNotFoundError(
                f"Roboflow export has no train images under {dfab}. counts={counts}"
            )
        print(
            f"dFab-7 ready at: {dfab}  train={counts['train']} valid={counts.get('valid', 0)}",
            flush=True,
        )

    def _fatal(exc: BaseException, step: str) -> None:
        _worker_fatal(exc, step)

    def run_cmd(args: list[str], label: str, *, stream: bool = False) -> None:
        _run_cmd(args, label, stream=stream, env=os.environ.copy())

    py = sys.executable
    step = "init"

    try:
        step = "setup (Roboflow only)"
        print("==> setup: download Roboflow v5 + v8, no baseline merge", flush=True)
        run_cmd(["bash", str(scripts / "setup.sh")], "setup.sh", stream=True)

        # setup.sh must not pip-install ultralytics with deps (would upgrade to cu130 torch).
        step = "re-pin torch after setup"
        print("==> re-pin torch cu124 after setup (setup pip must not override)", flush=True)
        _ensure_torch_worker(sys.executable)
        _verify_torch_stack(sys.executable, require_cuda=True)

        step = "train all models"
        print("==> train YOLOv5n + YOLOv5s + YOLOv8n", flush=True)
        run_cmd(["bash", str(scripts / "train_all_compare.sh")], "train_all_compare.sh", stream=True)

        summary_path = repo_dir / "runs" / "compare" / "all_models_summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing {summary_path}")

        import json

        models = json.loads(summary_path.read_text(encoding="utf-8"))
        summary = {
            "train_backend": "compare",
            "data_root": str(data_root),
            "models": models,
            "best_pt": models[-1]["best_pt"] if models else None,
            "summary_json": str(summary_path),
        }
        shutil.copy2(summary_path, exports_dir / "compare_summary.json")
        print(json.dumps(summary, indent=2), flush=True)
        return summary
    except BaseException as exc:
        _fatal(exc, step)


def _normalize_train_result(raw: object) -> dict:
    """Unwrap Flash/RunPod response shapes into the training summary dict."""
    import json

    if raw is None:
        raise RuntimeError("Empty result from endpoint (check RunPod logs).")

    if isinstance(raw, str):
        raw = json.loads(raw)

    if not isinstance(raw, dict):
        raise RuntimeError(f"Unexpected result type: {type(raw).__name__}: {raw!r}")

    if raw.get("success") is False or raw.get("error"):
        err = raw.get("error") or raw.get("traceback") or str(raw)
        raise RuntimeError(f"Remote training failed: {err}")

    if raw.get("best_pt"):
        return raw

    nested = raw.get("output")
    if isinstance(nested, dict):
        if nested.get("success") is False or nested.get("error"):
            err = nested.get("error") or nested.get("traceback") or str(nested)
            raise RuntimeError(f"Remote training failed: {err}")
        if nested.get("best_pt"):
            return nested

    raise RuntimeError(
        "Training response missing best_pt. Full payload:\n"
        f"{json.dumps(raw, indent=2) if isinstance(raw, dict) else raw!r}\n"
        "Check RunPod endpoint logs for the JSON summary printed at job end."
    )


async def main() -> None:
    _require_one_data_source(_flash_env())
    # Flash sentinel default is 90s — training needs hours (see run_flash_train.sh).
    os.environ.setdefault("FLASH_SENTINEL_TIMEOUT", str(_TRAIN_TIMEOUT_MS // 1000))
    print("Starting fabric YOLO training on RunPod Flash (RTX 4090)...")
    print(
        f"Client timeout: {os.environ['FLASH_SENTINEL_TIMEOUT']}s "
        "(install + download + train). Keep this terminal open.",
        flush=True,
    )
    print("This may take 1.5–3 hours. Do not interrupt.", flush=True)
    raw = await train_fabric_yolo(config={})
    result = _normalize_train_result(raw)
    print("\nTraining complete.")
    print(f"  best.pt:   {result['best_pt']}")
    if result.get("best_onnx"):
        print(f"  best.onnx: {result['best_onnx']}")
    else:
        print("  best.onnx: (skipped or failed — see ONNX_OPTIONAL / SKIP_ONNX)")
    print(f"  data:      {result['data_root']}")
    print("\nWeights on the worker (until volume/pod cleanup):")
    print(f"  {result['data_root']}/exports/best.pt")
    if result.get("best_onnx"):
        print(f"  {result['data_root']}/exports/best.onnx")
    print("\nCopy from RunPod console logs or attach a NetworkVolume for persistence.")


if __name__ == "__main__":
    asyncio.run(main())
