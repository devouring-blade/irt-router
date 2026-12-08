"""Bảo vệ ổ C và giới hạn 1 luồng CPU cho toàn bộ pipeline router v1.

Phải được import TRƯỚC torch, transformers, matplotlib, lightgbm, onnxruntime.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def setup_env(num_threads: int = 1) -> None:
    """Ép toàn bộ thư mục cache/temp sang ổ E: và giới hạn số luồng CPU."""
    env_map = {
        "HF_HOME": r"E:\Work_Space\_hf",
        "HUGGINGFACE_HUB_CACHE": r"E:\Work_Space\_hf\hub",
        "HF_MODULES_CACHE": r"E:\Work_Space\_hf\modules",
        "TORCH_HOME": r"E:\Work_Space\_hf\torch",
        "PIP_CACHE_DIR": r"E:\Work_Space\_pipcache",
        "TEMP": r"E:\Work_Space\_tmp",
        "TMP": r"E:\Work_Space\_tmp",
        "TMPDIR": r"E:\Work_Space\_tmp",
        "MPLCONFIGDIR": r"E:\Work_Space\_tmp\mpl",
        "JOBLIB_TEMP_FOLDER": r"E:\Work_Space\_tmp\joblib",
    }
    for k, v in env_map.items():
        cur = os.environ.get(k, "")
        if not cur or cur.upper().startswith("C:"):
            os.environ[k] = v
        Path(os.environ[k]).mkdir(parents=True, exist_ok=True)
        assert os.environ[k].upper().startswith("E:"), f"{k} không nằm trên ổ E: {os.environ[k]}"

    t_str = str(int(num_threads))
    os.environ["OMP_NUM_THREADS"] = t_str
    os.environ["MKL_NUM_THREADS"] = t_str
    os.environ["OPENBLAS_NUM_THREADS"] = t_str
    os.environ["NUMEXPR_NUM_THREADS"] = t_str
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def enforce_torch_single_thread() -> None:
    """Đặt torch.set_num_threads(1) theo quy tắc bắt buộc (máy 8 GB RAM)."""
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    assert torch.get_num_threads() == 1, f"torch.get_num_threads()={torch.get_num_threads()} != 1"
