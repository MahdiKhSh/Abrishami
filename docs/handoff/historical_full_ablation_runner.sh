#!/usr/bin/env bash
set -Eeuo pipefail

source /data/projects/unimatch_env.sh

export PROJECT_DIR=/data/projects/UniMatch-V2-Research-v2
export GPU_ID=0
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

source "$VENV_DIR/bin/activate"
cd "$PROJECT_DIR"

mkdir -p "$OUTPUT_ROOT/logs"

LOG="$OUTPUT_ROOT/logs/full_ablation_suite_s2026.log"
exec > >(tee -a "$LOG") 2>&1

BASE="configs/experiments/f10_full_evigeo_v2_1_stabilized_base_1_16.yaml"
F10="$OUTPUT_ROOT/F10_full_evigeo_v2_1_stabilized_dinov2_base_1_16_s2026"

echo "========== FULL ABLATION SUITE =========="
date
git log -1 --oneline

test -s "$BASE"
test -s "$F10/summary.json"
test -s "$F10/best_ema.pth"

L=$(awk 'END{print NR}' splits/cityscapes/1_16/labeled.txt)
U=$(awk 'END{print NR}' splits/cityscapes/1_16/unlabeled.txt)

echo "Labeled: $L | Unlabeled: $U"

test "$L" -eq 186
test "$U" -eq 2789

echo "========== GENERATE FULL ABLATION CONFIGS =========="

python - <<'PY'
from pathlib import Path
import copy
import yaml

from evigeo.config_schema import load_experiment_config

base_path = Path(
    "configs/experiments/"
    "f10_full_evigeo_v2_1_stabilized_base_1_16.yaml"
)

base = yaml.safe_load(base_path.read_text())

specs = [
    ("A1_full_no_dpr_v2_1_s2026", {"dpr"}),
    ("A2_full_no_mab_loss_v2_1_s2026", {"mab_loss"}),
    ("A3_full_no_sgmix_v2_1_s2026", {"sgmix"}),
    ("A4_full_no_featdistill_v2_1_s2026", {"hr_feat_distill"}),
    ("A5_full_no_sgmix_no_featdistill_v2_1_s2026",
     {"sgmix", "hr_feat_distill"}),
]

for exp_id, disabled in specs:
    cfg = copy.deepcopy(base)

    cfg["experiment_id"] = exp_id
    cfg["stage"] = "full100"
    cfg["description"] = (
        f"Full official Cityscapes 1/16 ablation, "
        f"180 epochs, seed 2026; disabled={sorted(disabled)}; "
        "EviGeo-SSL v2.1 stabilization enabled."
    )

    cfg["seed"] = 2026
    cfg["epochs"] = 180
    cfg["schedule_epochs"] = 180

    cfg.pop("stop_at_epoch", None)
    cfg.pop("resume_from_checkpoint", None)

    cfg["labeled_id_path"] = "splits/cityscapes/1_16/labeled.txt"
    cfg["unlabeled_id_path"] = "splits/cityscapes/1_16/unlabeled.txt"

    cfg["logging"]["save_path"] = (
        "${OUTPUT_ROOT:-/data/outputs/unimatch_v2}/" + exp_id
    )

    for module in ("dpr", "mab_loss", "sgmix", "hr_feat_distill"):
        cfg["research"][module]["enabled"] = module not in disabled

    cfg["research"]["stabilization"]["enabled"] = True
    cfg["research"]["uses_external_pretrained_model"] = False

    filename = (
        "configs/experiments/" + exp_id.lower() + ".yaml"
    )
    path = Path(filename)

    if path.exists():
        existing = yaml.safe_load(path.read_text())
        if existing != cfg:
            raise RuntimeError(f"Existing config differs: {path}")
    else:
        path.write_text(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        )

    validated = load_experiment_config(path)

    assert validated["epochs"] == 180
    assert validated["seed"] == 2026
    assert validated["research"]["stabilization"]["enabled"]

    for module in ("dpr", "mab_loss", "sgmix", "hr_feat_distill"):
        assert validated["research"][module]["enabled"] == (
            module not in disabled
        )

    print("CONFIG OK:", exp_id)

print("ALL FIVE CONFIGS VALIDATED")
PY

echo "========== PYTEST =========="
pytest -q tests/

echo "========== CHECK GPU AVAILABILITY =========="

GPU_APPS=$(nvidia-smi \
    --query-compute-apps=pid,process_name,used_memory \
    --format=csv,noheader)

if [[ -n "${GPU_APPS//[[:space:]]/}" ]]; then
    echo "ERROR: GPU has active compute processes:"
    echo "$GPU_APPS"
    exit 1
fi

nvidia-smi

echo "========== EXPERIMENT SEQUENCE =========="

EXPS=(
A1_full_no_dpr_v2_1_s2026
A2_full_no_mab_loss_v2_1_s2026
A3_full_no_sgmix_v2_1_s2026
A4_full_no_featdistill_v2_1_s2026
A5_full_no_sgmix_no_featdistill_v2_1_s2026
)

for EXP in "${EXPS[@]}"; do

    CFG="configs/experiments/${EXP,,}.yaml"
    DIR="$OUTPUT_ROOT/$EXP"

    echo
    echo "========================================"
    echo "STARTING $EXP"
    date
    echo "========================================"

    if [ -s "$DIR/summary.json" ]; then
        echo "Already completed: $EXP"
        continue
    fi

    if [ -e "$DIR" ]; then
        echo "ERROR: Partial output exists: $DIR"
        echo "Inspect before resuming."
        exit 1
    fi

    python tools/train_research.py --config "$CFG"

    test -s "$DIR/summary.json"
    test -s "$DIR/best_ema.pth"

    echo "COMPLETED: $EXP"
    date
    nvidia-smi
done

echo "========== EXPORT FINAL ABLATION COMPARISON =========="

python tools/export_results.py \
    --exp-dirs \
    "$F10" \
    "$OUTPUT_ROOT/${EXPS[0]}" \
    "$OUTPUT_ROOT/${EXPS[1]}" \
    "$OUTPUT_ROOT/${EXPS[2]}" \
    "$OUTPUT_ROOT/${EXPS[3]}" \
    "$OUTPUT_ROOT/${EXPS[4]}" \
    --output-dir "$OUTPUT_ROOT/full_ablation_report_s2026"

cat "$OUTPUT_ROOT/full_ablation_report_s2026/comparison_table.md"

echo "========== ALL ABLATIONS COMPLETED =========="
date
