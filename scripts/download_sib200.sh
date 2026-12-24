#!/usr/bin/env bash
# Download the SIB-200 files the first-token experiments use into data/sib200/ (or $HYBRIDMEM_DATA/sib200/).
# Layout expected by the code: data/sib200/data/<lang>/{train,dev,test}.tsv and data/sib200/rus_Cyrl/ (a copy of data/rus_Cyrl).
# Licence: CC BY-SA 4.0 (dataset card of Davlan/sib200).
set -euo pipefail
DEST="${HYBRIDMEM_DATA:-data}/sib200"
mkdir -p "$DEST"
for L in eng_Latn fra_Latn deu_Latn spa_Latn rus_Cyrl; do
  hf download Davlan/sib200 --repo-type dataset --include "data/$L/*" --local-dir "$DEST"
done
mkdir -p "$DEST/rus_Cyrl" && cp "$DEST/data/rus_Cyrl/"*.tsv "$DEST/rus_Cyrl/"
echo "SIB-200 in $DEST"
