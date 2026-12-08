"""Hỗ trợ Bước 7 (run_all.ps1): Chỉ tính embedding và chạy lại 5-fold OOF cho đúng cấu hình đã chốt
trong data/router/v1/predictor_chosen.json (kèm mốc gốc C0), KHÔNG chạy lại 4 vòng thử nghiệm.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import env_guard  # noqa: E402

env_guard.setup_env(num_threads=1)

from step3_experiments import run_cv_experiment  # noqa: E402

DATA_DIR = ROOT / "data" / "router" / "v1"
PY_EXE = str(ROOT / ".venv" / "Scripts" / "python.exe")


def _ensure_emb(emb_cfg: str, model_key: str, b_mode: str) -> None:
    npy_p = DATA_DIR / "emb" / f"{emb_cfg}.npy"
    all_ids = json.loads((DATA_DIR / "ids.json").read_text(encoding="utf-8"))
    import numpy as np

    if npy_p.exists():
        arr = np.load(npy_p, mmap_mode="r")
        if arr.shape[0] == len(all_ids):
            return
    subprocess.run(
        [PY_EXE, str(HERE / "step3_embed.py"), "--worker", emb_cfg, model_key, b_mode, "--force"],
        check=True,
    )


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    chosen_path = DATA_DIR / "predictor_chosen.json"
    if not chosen_path.exists():
        raise FileNotFoundError(f"Chưa có {chosen_path}!")

    chosen = json.loads(chosen_path.read_text(encoding="utf-8"))
    spec = chosen["spec"]

    # 2026-12-08: chỉ chạy cấu hình đã chốt (bỏ mốc C0)
    _ensure_emb(spec["emb_cfg"], spec["model_key"], spec["b_mode"])
    if chosen["chosen_config"] != "A1_C0_e5_base":
        run_cv_experiment(
            name=chosen["chosen_config"],
            round_name=spec.get("round", "chosen"),
            description=spec["description"],
            emb_cfg=spec["emb_cfg"],
            feat_groups=spec["feat_groups"],
            head_type=spec["head_type"],
            calibration=spec["calibration"],
            force=True,
        )


if __name__ == "__main__":
    main()
