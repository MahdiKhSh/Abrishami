#!/usr/bin/env bash
# Download a verified A4 checkpoint. No Git credentials are embedded.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
REPO=MahdiKhSh/Abrishami
FULL=A4_best_ema.pth
COMPACT=A4_best_ema_inference.pth
PRIORITY=evigeo-paper-backup-20261215
mkdir -p weights
WORK=$(mktemp -d "$PWD/weights/.download.XXXXXX")
trap 'rm -rf -- "$WORK"' EXIT
if [[ -e weights/$FULL ]]; then
    echo "weights/$FULL already exists. Move it aside if a fresh verified download is needed."
    exit 1
fi
command -v gh >/dev/null || { echo 'Install GitHub CLI (gh) first.'; exit 1; }
public_release() {
    local draft
    draft=$(gh release view "$1" --repo "$REPO" --json isDraft --jq .isDraft 2>/dev/null) || return 1
    [[ "$draft" == false ]]
}
try_full() {
    local tag="$1"
    public_release "$tag" || return 1
    mkdir -p "$WORK/full"
    rm -f -- "$WORK/full/$FULL" "$WORK/full/SHA256SUMS.txt"
    gh release download "$tag" --repo "$REPO" --pattern "$FULL" --pattern SHA256SUMS.txt --dir "$WORK/full" || return 1
    (
      cd "$WORK/full" || exit 1
      awk '$2 == "A4_best_ema.pth" || $2 == "*A4_best_ema.pth" {print}' SHA256SUMS.txt > selected.sha256
      test -s selected.sha256 && sha256sum -c selected.sha256
    ) || return 1
    mv "$WORK/full/$FULL" "weights/$FULL" || return 1
    cp "$WORK/full/selected.sha256" "weights/$FULL.sha256" || return 1
    echo "Verified full checkpoint from $tag: weights/$FULL"
}
for tag in evigeo-v2.1-full-ablation-20261215T071933Z evigeo-v2.1-full-ablation-20261212T163905Z; do
    if try_full "$tag"; then exit 0; fi
done
public_release "$PRIORITY" || { echo 'No published A4 release available yet; consult Releases.'; exit 1; }
mkdir -p "$WORK/compact"
cd "$WORK/compact"
gh release download "$PRIORITY" --repo "$REPO" --pattern "$COMPACT.sha256"
if gh release download "$PRIORITY" --repo "$REPO" --pattern "$COMPACT"; then
    :
else
    gh release download "$PRIORITY" --repo "$REPO" --pattern "$COMPACT.parts.sha256" --pattern "$COMPACT.part[0-9]*"
    sha256sum -c "$COMPACT.parts.sha256"
    # Reassemble in the exact manifest order, not in arbitrary listing order.
    while read -r hash name; do
        name=${name#\*}
        [[ "$name" =~ ^A4_best_ema_inference\.pth\.part[0-9]+$ ]] || exit 1
        cat -- "$name"
    done < "$COMPACT.parts.sha256" > "$COMPACT"
fi
sha256sum -c "$COMPACT.sha256"
# Work directory is inside weights/; use absolute paths to avoid cwd dependence.
DEST=$(dirname "$WORK")
mv "$COMPACT" "$DEST/$FULL"
awk -v n="$FULL" '{print $1 "  " n}' "$COMPACT.sha256" > "$DEST/$FULL.sha256"
echo "Verified compact EMA checkpoint: $DEST/$FULL"
