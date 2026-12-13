#!/usr/bin/env bash
# Downloads the TU benchmarks, the public splits of Errica et al. (2020) and BREC.
# Usage: bash scripts/fetch_data.sh          (TU originals + splits + BREC)
#        bash scripts/fetch_data.sh --gin    (also the GIN copies used by configs/smoke_gin.yaml)
set -euo pipefail
cd "$(dirname "$0")/.."

TU_URL="https://www.chrsmrrs.com/graphkerneldatasets"
DATASETS="MUTAG PTC_MR NCI1 NCI109 PROTEINS DD ENZYMES IMDB-BINARY IMDB-MULTI REDDIT-BINARY Mutagenicity BZR COX2"

mkdir -p data/TU external
for ds in $DATASETS; do
  if [ ! -f "data/TU/$ds/${ds}_A.txt" ]; then
    echo "downloading $ds"
    curl -fsSL -o "data/TU/$ds.zip" "$TU_URL/$ds.zip"
    unzip -q -o "data/TU/$ds.zip" -d data/TU && rm "data/TU/$ds.zip"
  fi
done

# Public splits (GPL-3.0 repository; we only read the JSON files)
if [ ! -d external/gnn-comparison ]; then
  git clone --depth 1 https://github.com/diningphil/gnn-comparison.git external/gnn-comparison
fi

# BREC (graph6 strings, no pickle)
if [ ! -f external/BREC/brec_v3.npy ]; then
  git clone --depth 1 https://github.com/GraphPKU/BREC.git external/BREC_repo
  mkdir -p external/BREC
  unzip -q -o external/BREC_repo/BREC_data_all.zip brec_v3.npy -d external/BREC
fi

if [ "${1:-}" = "--gin" ]; then
  if [ ! -d data/gin ]; then
    git clone --depth 1 https://github.com/weihua916/powerful-gnns.git external/powerful-gnns
    mkdir -p data/gin && unzip -q -o external/powerful-gnns/dataset.zip -d data/gin_tmp
    mv data/gin_tmp/dataset/* data/gin/ && rm -rf data/gin_tmp
  fi
fi
echo "done"
