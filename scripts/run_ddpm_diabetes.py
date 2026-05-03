"""Run FGKAN-TabDDPM on diabetes_hospital only.

Usage:
    python scripts/run_ddpm_diabetes.py

This is a minimal launcher that reuses the full main_experiment.py
pipeline but targets only diabetes_hospital × fgkan-TabDDPM × seeds [42,43,44].
After this completes, run:
    python scripts/patch_composite_figures.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Import before mutating so the module-level blocks (copy.deepcopy etc.) run first
from main_experiment import USER_CONFIG, main  # noqa: E402

# ---- Override to target only this dataset/model ----
USER_CONFIG["datasets"] = ["diabetes_hospital"]
USER_CONFIG["models"] = ["fgkan-TabDDPM"]
USER_CONFIG["seeds"] = [42]
USER_CONFIG["export_tables"] = False
USER_CONFIG["make_figures"] = False

if __name__ == "__main__":
    main()
