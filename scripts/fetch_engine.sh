#!/usr/bin/env bash
# Fetch and build the pinned Fairy-Stockfish bughouse search core and NNUE.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENGINE_DIR="$ROOT/engine"
mkdir -p "$ENGINE_DIR"
COMMIT="4779441312a5ddfbee5e340ce46a6b95d23cd421"
NNUE_SHA="cd8cceab93fed185b79932414d1a0823f40e15a09ca9776ceab7c9c5272ddc13"

if [ ! -f "$ENGINE_DIR/bughouse-cd8cceab93fe.nnue" ]; then
  echo "Downloading bughouse NNUE..."
  curl -L -o "$ENGINE_DIR/bughouse-cd8cceab93fe.nnue" \
    "https://drive.google.com/u/0/uc?id=1qZVSzm5G_KRc33YCqmsPM6Ayxo3CI4ME&export=download"
fi
echo "$NNUE_SHA  $ENGINE_DIR/bughouse-cd8cceab93fe.nnue" | sha256sum -c -

if [ ! -x "$ENGINE_DIR/fairy-stockfish" ]; then
  TMP="$(mktemp -d)"
  trap 'rm -rf "$TMP"' EXIT
  echo "Cloning Fairy-Stockfish @ $COMMIT..."
  git clone https://github.com/fairy-stockfish/Fairy-Stockfish.git "$TMP/FSF"
  git -C "$TMP/FSF" checkout "$COMMIT"
  echo "Building (ARCH=x86-64-modern)..."
  make -C "$TMP/FSF/src" -j"$(nproc)" build ARCH=x86-64-modern
  cp "$TMP/FSF/src/stockfish" "$ENGINE_DIR/fairy-stockfish"
  chmod +x "$ENGINE_DIR/fairy-stockfish"
fi
echo "Engine ready:"
"$ENGINE_DIR/fairy-stockfish" <<'UCI' | grep -E "^id name|uciok"
uci
quit
UCI
