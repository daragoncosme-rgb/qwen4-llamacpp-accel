#!/usr/bin/env bash
# Clones llama.cpp (if needed), checks out the base commit and applies the patch series as commits.
#   ./scripts/linux/prepare.sh [llama.cpp dir] [commit or tag]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LLAMA="${1:-$ROOT/llama.cpp}"
BASE="${2:-feee865ca632e12074ea7bf8b40f4ea4b4de5499}"
BRANCH=qwen4-accel
[ -d "$LLAMA/.git" ] || git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git "$LLAMA"
cd "$LLAMA"
git diff --quiet && git diff --cached --quiet || { echo "llama.cpp has uncommitted changes"; exit 1; }
git fetch --no-tags origin "$BASE"
git checkout -q -f -B "$BRANCH" "FETCH_HEAD^{commit}"
export GIT_AUTHOR_NAME=qwen4-accel GIT_AUTHOR_EMAIL=qwen4-accel@localhost GIT_COMMITTER_NAME=qwen4-accel GIT_COMMITTER_EMAIL=qwen4-accel@localhost
i=0
grep -v '^\s*#' "$ROOT/patches/series" | grep -v '^\s*$' | while read -r p; do
  i=$((i+1)); d=$(printf '2026-12-01T00:00:%02dZ' "$i")
  echo "  applying $p"
  GIT_AUTHOR_DATE=$d GIT_COMMITTER_DATE=$d git am --3way --committer-date-is-author-date "$ROOT/patches/$p" >/dev/null
done
echo "Ready: $LLAMA on $BRANCH = $BASE + patches (HEAD $(git rev-parse --short=12 HEAD))"
