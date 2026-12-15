#!/usr/bin/env bash
# Documentation-only handoff. Never launches training or GPU evaluation.
set -Eeuo pipefail
SRC=$(cd "$(dirname "$0")" && pwd)
PROJECT=${PROJECT_DIR:-/data/projects/UniMatch-V2-Research-v2}
OUT=${OUTPUT_ROOT:-/data/outputs/unimatch_v2}
PAPER="$OUT/paper_export_20261215"
PY=${PYTHON_BIN:-/data/venvs/unimatch_v2/bin/python}
BRANCH=unimatch-v2-evigeo
DOC=docs/handoff
SNAP=publication/ablation_snapshots/20261215T071933Z

cd "$PROJECT"
exec 9>"$PROJECT/.git/evigeo_handoff.lock"
flock -n 9 || { echo 'A handoff installation is already running'; exit 1; }
test "$(git branch --show-current)" = "$BRANCH" || { echo "Expected branch $BRANCH"; exit 1; }
git diff --cached --quiet || { echo 'Unrelated staged changes; inspect git status before rerunning.'; exit 1; }
for f in "$SNAP/all_results.csv" "$SNAP/all_results.json" tools/train_research.py tools/eval_checkpoint.py \
    evigeo/models/evigeo_dpt.py splits/cityscapes/val.txt splits/cityscapes/1_16/labeled.txt splits/cityscapes/1_16/unlabeled.txt \
    configs/experiments/f10_full_evigeo_v2_1_stabilized_base_1_16.yaml \
    configs/experiments/a1_full_no_dpr_v2_1_s2026.yaml \
    configs/experiments/a2_full_no_mab_loss_v2_1_s2026.yaml \
    configs/experiments/a3_full_no_sgmix_v2_1_s2026.yaml \
    configs/experiments/a4_full_no_featdistill_v2_1_s2026.yaml \
    configs/experiments/a5_full_no_sgmix_no_featdistill_v2_1_s2026.yaml; do
    test -s "$f" || { echo "Required file missing: $f"; exit 1; }
done
mkdir -p "$DOC/figures" "$DOC/tables" "$DOC/validation"
if [ ! -e "$DOC/UPSTREAM_README.md" ]; then
    if ! git show d62e2553824335389d6456e9770065d878a2935c:README.md > "$DOC/UPSTREAM_README.md"; then
        cp README.md "$DOC/UPSTREAM_README.md"
    fi
fi
install -m 644 "$SRC/README.md" README.md
install -m 644 "$SRC/paper_export_portable.py" tools/paper_export_portable.py
install -m 644 "$SRC/handoff_infer.py" tools/handoff_infer.py
install -m 755 "$SRC/download_selected_weights.sh" tools/download_selected_weights.sh
# Preserve the installer for later refreshes of figures and completed inference tables.
mkdir -p "$DOC/installer"
for f in README.md paper_export_portable.py handoff_infer.py download_selected_weights.sh install_handoff.sh; do
    if [ "$(realpath "$SRC/$f")" != "$(realpath -m "$DOC/installer/$f")" ]; then
        cp "$SRC/$f" "$DOC/installer/$f"
    fi
done
# Avoid publishing machine-specific editable URLs, credentials, or unrelated pip options.
"$PY" -m pip freeze | "$PY" -c 'import re,sys; print("\n".join(s for s in (x.strip() for x in sys.stdin) if re.fullmatch(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+!\-]+", s)))' > "$DOC/requirements-a100.txt"
grep -qi '^torch==' "$DOC/requirements-a100.txt" || { echo 'Could not capture installed torch version'; exit 1; }
if [ -f /data/projects/run_full_ablation_suite.sh ]; then
    cp /data/projects/run_full_ablation_suite.sh "$DOC/historical_full_ablation_runner.sh"
fi
export PAPER DOC SNAP
"$PY" - <<'PY'
import csv
import json
import os
import shutil
import urllib.parse
from pathlib import Path

paper=Path(os.environ['PAPER']); doc=Path(os.environ['DOC']); snap=Path(os.environ['SNAP'])
fig=doc/'figures'; tab=doc/'tables'; val=doc/'validation'
# Copy only completed aggregate figures and numerical outputs, never RGB or GT images.
for p in sorted((paper/'figures').glob('*')):
    if p.is_file() and p.suffix.lower() in {'.png','.svg','.pdf'} and p.name.startswith(('recorded_','comparison_','inference_','ablation_delta','cityscapes_legend')):
        if 0 < p.stat().st_size < 25*1024**2:
            shutil.copy2(p,fig/p.name)
for p in sorted((paper/'tables').glob('*.csv')):
    if p.is_file() and 0 < p.stat().st_size < 25*1024**2:
        shutil.copy2(p,tab/p.name)
models=['Baseline','F10','A1','A2','A3','A4','A5']
results=[]
for k in models:
    d=paper/'predictions'/k
    summary=d/'inference_summary.json'
    if not summary.is_file(): continue
    try:
        data=json.loads(summary.read_text())
        if int(data['images'])!=500 or data['model']!=k: continue
        float(data['miou']); float(data['ece']); float(data['pixel_accuracy'])
    except (ValueError,TypeError,KeyError,OSError): continue
    dst=val/k; dst.mkdir(exist_ok=True)
    for name in ('inference_summary.json','per_class.csv','per_image.csv','calibration.csv','confusion.npy'):
        p=d/name
        if p.is_file() and 0 < p.stat().st_size < 25*1024**2: shutil.copy2(p,dst/name)
    results.append(data)
# Preview a fixed, non-cherry-picked subset of already generated prediction masks.
# This contains no source RGB, ground truth, overlay or error-map pixels.
try:
    from PIL import Image, ImageDraw, ImageFont
    keys=['Baseline','F10','A4']
    samples=[d for d in sorted((paper/'qualitative').glob('*')) if d.is_dir() and all((d/f'{k}_mask.png').is_file() for k in keys)][:3]
    if samples:
        w,h=480,240; gap=12; top=46; rowlabel=24
        board=Image.new('RGB',(w*3+gap*4,top+len(samples)*(h+rowlabel+gap)+gap),(255,255,255))
        draw=ImageDraw.Draw(board)
        try:
            heading=ImageFont.truetype('DejaVuSans.ttf',21); small=ImageFont.truetype('DejaVuSans.ttf',14)
        except OSError:
            heading=small=ImageFont.load_default()
        for j,k in enumerate(keys):
            draw.text((gap+j*(w+gap)+8,12),'A4 — Selected' if k=='A4' else k,fill=(30,40,55),font=heading)
        for i,d in enumerate(samples):
            y=top+i*(h+rowlabel+gap)
            draw.text((gap,y),d.name,fill=(35,45,60),font=small)
            for j,k in enumerate(keys):
                m=Image.open(d/f'{k}_mask.png').convert('RGB').resize((w,h),Image.Resampling.NEAREST)
                board.paste(m,(gap+j*(w+gap),y+rowlabel))
        board.save(fig/'qualitative_prediction_masks.png',optimize=True)
except Exception as exc:
    print('Optional mask preview skipped:',exc,flush=True)
# Validate the delivered headline values against the published CSV.
with (snap/'all_results.csv').open(newline='') as f: rows=list(csv.DictReader(f))
assert {r['experiment'] for r in rows}=={'F10','A1','A2','A3','A4','A5'}
for r in rows:
    assert r['status']=='COMPLETED' and int(r['epochs_completed'])==180
    assert int(r['optimizer_steps'])==62820
assert abs(float(next(r for r in rows if r['experiment']=='A4')['best_ema_miou'])-84.522)<.0006
index=['# Results and downloadable artifacts','','## Recorded results (all completed)','',
       '[Final report](../../'+str(snap)+'/README.md) · [CSV](../../'+str(snap)+'/all_results.csv) · [JSON](../../'+str(snap)+'/all_results.json) · [Training log](../../'+str(snap)+'/training_epoch_log.txt) · [Provenance](../../'+str(snap)+'/provenance.json)','','| Experiment | Epoch history | Summary | Config |','|---|---|---|---|']
for k in ['F10','A1','A2','A3','A4','A5']:
    rel='../../'+str(snap)+'/'+k
    index.append(f'| {k} | [CSV]({rel}/metrics_epoch.csv) | [JSON]({rel}/summary.json) | [YAML]({rel}/experiment.yaml) |')
index += ['','## Independent validation results','', 'Only models with a completed 500-image inference summary are listed. This section can be refreshed by the installer after additional existing-checkpoint inference finishes. The original training-evaluator numbers remain in the main README.','', '| Model | mIoU (%) | Pixel accuracy (%) | ECE (%) | Artifacts |','|---|---:|---:|---:|---|']
for d in results:
    k=d['model']; links=[]
    for n,label in [('inference_summary.json','Summary'),('per_class.csv','Class IoU'),('per_image.csv','Image scores'),('calibration.csv','Calibration'),('confusion.npy','Confusion')]:
        if (val/k/n).exists(): links.append(f'[{label}](validation/{k}/{n})')
    index.append(f"| {k} | {float(d['miou']):.6f} | {float(d['pixel_accuracy']):.6f} | {float(d['ece']):.6f} | {' · '.join(links)} |")
if not results: index.append('| Not copied yet | — | — | — | — |')
index+=['','## Figures','','Vector formats are available where generated. Raw Cityscapes images and ground truth are excluded.','']
for p in sorted(fig.glob('*.png')):
    links=[f'[PNG](figures/{urllib.parse.quote(p.name)})']
    for ext in ('.pdf','.svg'):
        q=p.with_suffix(ext)
        if q.exists(): links.append(f'[{ext[1:].upper()}](figures/{urllib.parse.quote(q.name)})')
    index.append(f'- {p.stem.replace("_"," ")}: '+' · '.join(links))
if not list(fig.glob('*.png')): index.append('No figure files copied yet.')
index+=['','## Tables','']
for p in sorted(tab.glob('*.csv')): index.append(f'- [{p.name}](tables/{urllib.parse.quote(p.name)})')
index+=['','## Checkpoint releases','','Use the [Releases page](https://github.com/MahdiKhSh/Abrishami/releases) to inspect currently published assets. A listed tag or draft is not evidence of a completed upload.','',
        '| Release | Intended contents |','|---|---|','| [F10 original release](https://github.com/MahdiKhSh/Abrishami/releases/tag/evigeo-v2.1-cityscapes-f10-s2026-20261206) | F10 full EMA and Student checkpoints |',
        '| [Final full ablation release](https://github.com/MahdiKhSh/Abrishami/releases/tag/evigeo-v2.1-full-ablation-20261215T071933Z) | A1–A5 best full EMA and Student checkpoints |',
        '| [Priority paper backup](https://github.com/MahdiKhSh/Abrishami/releases/tag/evigeo-paper-backup-20261215) | Compact EMA checkpoints, generated predictions and backup archives, as uploaded |',
        '', 'For the compact A4 release, download the `.sha256`, `.parts.sha256` (if split) and all numbered `.partNNNN` assets. The helper `bash tools/download_selected_weights.sh` checks the part and reconstructed-file manifests. A manual Linux reassembly is `sha256sum -c A4_best_ema_inference.pth.parts.sha256`, then `cat A4_best_ema_inference.pth.part[0-9]* > A4_best_ema_inference.pth`, then `sha256sum -c A4_best_ema_inference.pth.sha256`. Do not run the manual reassembly until every numbered part is present.','',
        '## Reproduction resources','','[Pinned packages](requirements-a100.txt) · [Original README archive](UPSTREAM_README.md) · [Main README](../../README.md).']
if (doc/'historical_full_ablation_runner.sh').exists():
    index+=['','[Historical A100 ablation runner](historical_full_ablation_runner.sh) is archived for provenance only; it uses the original server paths and should not be used as a portable launcher. Follow the main README for a fresh run.']
(doc/'RESULTS_INDEX.md').write_text('\n'.join(index)+'\n')
preview=['### Visual results','']
for name,title in [('comparison_best_ema.png','Best validation mIoU'),('recorded_ema_miou.png','Validation mIoU across 180 epochs'),('inference_class_iou_heatmap.png','Per-class IoU from completed independent validation'),('qualitative_prediction_masks.png','Prediction masks: fixed selected validation examples')]:
    if (fig/name).is_file():
        preview+=['**'+title+'**','',f'![{title}](docs/handoff/figures/{name})','']
if (fig/'qualitative_prediction_masks.png').exists(): preview+=['The mask-only panel compares the first three available examples in sorted order from the fixed qualitative sample set. It excludes original RGB and ground-truth imagery.','']
preview+=['[Browse all available figures and data →](docs/handoff/RESULTS_INDEX.md)','']
p=Path('README.md'); p.write_text(p.read_text().replace('<!-- HANDOFF_FIGURES -->','\n'.join(preview)))
print(f'Prepared {len(list(fig.glob("*.png")))} PNG figures and {len(results)} completed independent validation records.')
PY

# CPU-only syntax validation, no training and no inference.
"$PY" -m py_compile tools/handoff_infer.py tools/paper_export_portable.py
bash -n tools/download_selected_weights.sh
bash -n "$DOC/installer/install_handoff.sh"

# Commit only handoff files; do not stage unrelated mode changes or local split directories.
paths=(README.md "$DOC" tools/paper_export_portable.py tools/handoff_infer.py tools/download_selected_weights.sh)
git diff --cached --quiet || { echo 'Another Git operation staged changes; rerun after it completes.'; exit 1; }
git add -f -- "${paths[@]}"
git diff --cached --stat -- "${paths[@]}"
git diff --cached --check -- README.md tools/paper_export_portable.py tools/handoff_infer.py tools/download_selected_weights.sh
if ! git diff --cached --quiet -- "${paths[@]}"; then
    git commit --only -m 'docs(evigeo): complete research handoff, results and reproducible inference' -- "${paths[@]}"
else
    echo 'Handoff files are already committed.'
fi
commit=$(git rev-parse HEAD)
git push origin "HEAD:refs/heads/$BRANCH"
remote=$(git ls-remote origin "refs/heads/$BRANCH" | awk 'NR==1 {print $1}')
if [ "$remote" != "$commit" ]; then
    echo "Remote HEAD changed concurrently: $remote; handoff commit: $commit"
    echo 'Confirm the handoff commit is present in the remote branch history.'
else
    echo "HANDOFF PUSHED AND VERIFIED: $commit"
fi
echo 'README: https://github.com/MahdiKhSh/Abrishami/tree/unimatch-v2-evigeo'
echo 'RESULTS: https://github.com/MahdiKhSh/Abrishami/blob/unimatch-v2-evigeo/docs/handoff/RESULTS_INDEX.md'
echo 'Release completion is separate; verify published assets on GitHub.'
