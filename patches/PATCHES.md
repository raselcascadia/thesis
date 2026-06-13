# YOLOv5 patches (fabric-defect / Mac + RunPod)

Applied on top of YOLOv5 v6.2 in `yolov5/`:

| File | Change |
|------|--------|
| `utils/general.py` | `torch_load(..., weights_only=False)` for PyTorch ≥2.6 |
| `train.py`, `models/experimental.py`, `utils/loggers/__init__.py` | Same `torch_load` fix |
| `utils/dataloaders.py` | `np.int` → `int` (NumPy 2.x) |
| `models/common.py` | `np.float` → `np.float64` |
| `utils/autoanchor.py` | `dtype=torch.float32` for MPS/CUDA anchor tensors |
| `utils/plots.py` | `pil_text_size()` using `font.getbbox` (Pillow ≥10) |
| `utils/general.py` | `check_font()` — do not crash if Arial.ttf download fails (RunPod network) |
| `train.py` | `check_requirements(exclude=('torch', 'torchvision'))` — avoid pip torch upgrade on worker |

RunPod uses **CUDA**; MPS-specific fixes are harmless there.
