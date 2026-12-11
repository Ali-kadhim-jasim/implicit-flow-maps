#!/bin/sh
# Re-run all replicas with a wider and a narrower stationarity band; nothing else changes.
# Usage: CTF4SCIENCE_DIR=/path/to/ctf4science sh band_sensitivity.sh
set -e
here=$(cd "$(dirname "$0")" && pwd)
for spec in "0.3333 3.0 wide" "0.6667 1.5 narrow"; do
  set -- $spec; lo=$1; hi=$2; tag=$3
  d="$here/band_$tag"; rm -rf "$d"; cp -r "$here/ifm" "$d"; cd "$d"
  sed -i "s/and 0.5 < r < 2.0 /and $lo < r < $hi /" ifm.py
  sed -i "s/np.all((r > 0.5) \& (r < 2))/np.all((r > $lo) \& (r < $hi))/" pool.py shoot.py
  rm -f replicas.json
  python replicas.py ks; python replicas.py lz
  cd "$here"
done
