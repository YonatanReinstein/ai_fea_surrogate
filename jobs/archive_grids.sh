#!/bin/bash
# Run on newton during the build: moves finished full/ files to /mnt/public (copy, compare
# byte for byte, then delete the home copy). Stops when STOP_MOVER exists and full/ is empty.
#   setsid nohup jobs/archive_grids.sh SRC DST > logs/archive_grids.log 2>&1 &
export SRC=$1 DST=$2; mkdir -p "$DST/full"
one(){ d=$DST/full/$1
 cp "$SRC/full/$1" "$d.part" && cmp -s "$SRC/full/$1" "$d.part" && mv "$d.part" "$d" && rm "$SRC/full/$1" || echo "$(date) FAILED $1"; }
export -f one
while :; do
 L=$(ls "$SRC/full" | grep -E '^[0-9]{5}\.npz$')
 [ -z "$L" ] && [ -e "$SRC/STOP_MOVER" ] && break
 [ -n "$L" ] && echo "$L" | xargs -P 5 -I{} bash -c 'one {}'
 cp -u "$SRC"/*.json "$DST/"; echo "$(date) archived $(ls "$DST/full" | grep -c 'npz$')"; sleep 20
done; echo stopped
