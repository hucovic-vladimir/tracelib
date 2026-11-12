#!/usr/bin/env bash
# Fetch tokenizers-cpp at the pinned upstream commit and apply tracelib's local patch
# (adds native text-pair encoding used by the NLI / cross-encoder model wrappers).
# Only needed for -DTRACELIB_ENABLE_EMBEDDINGS=ON builds.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="$HERE/tokenizers-cpp"
UPSTREAM="https://github.com/mlc-ai/tokenizers-cpp"
COMMIT="acbdc5a27ae01ba74cda756f94da698d40f11dfe"
if [[ -d "$DEST/.git" ]]; then
    echo "tokenizers-cpp already present at $DEST (branch: $(git -C "$DEST" branch --show-current))"
    exit 0
fi
git clone "$UPSTREAM" "$DEST"
git -C "$DEST" checkout -b tracelib-pair-encoding "$COMMIT"
git -C "$DEST" apply "$HERE/patches/tokenizers-cpp-pair-encoding.patch"
git -C "$DEST" submodule update --init --recursive
echo "tokenizers-cpp ready (patched, uncommitted) at $DEST"
