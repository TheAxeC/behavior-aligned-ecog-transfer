#!/bin/bash
# Downloads the two public datasets the revision jobs read that cannot be shipped with the code, into the folders
# run_all.sh checks. Run it once, on a machine with internet and the space (on the University of Twente cluster the
# login node; downloading is the only thing it does there):
#   bash hpc/fetch_data.sh ajile12      the 12 AJILE12 sessions the coverage audit reads, 171 GB, to ~/data/ajile12
#   bash hpc/fetch_data.sh way-eeg-gal  the 12 WAY-EEG-GAL participant archives, about 10 GB, to ~/data/way-eeg-gal
# A file already there at its full size is skipped, so an interrupted download is resumed by running it again.
set -euo pipefail
export PYTHONNOUSERSITE=1

fetch() {   # <url> <file> <size in bytes>
  local url="$1" out="$2" size="$3"
  if [ -f "$out" ] && [ "$(stat -c %s "$out")" = "$size" ]; then echo "have  $out"; return; fi
  echo "fetch $out"
  curl -fL --retry 5 -C - -o "$out" "$url"
  [ "$(stat -c %s "$out")" = "$size" ] || { echo "ERROR: $out is not $size bytes" >&2; exit 1; }
}

case "${1:-}" in
  ajile12)
    # DANDI dandiset 000055, version 0.220127.0436: one session per subject, the sessions the reported audit read.
    OUT="${AJILE_RAW:-$HOME/data/ajile12}"; mkdir -p "$OUT"
    API=https://api.dandiarchive.org/api/dandisets/000055/versions/0.220127.0436/assets/
    for s in sub-01/sub-01_ses-7 sub-02/sub-02_ses-5 sub-03/sub-03_ses-6 sub-04/sub-04_ses-3 sub-05/sub-05_ses-7 \
             sub-06/sub-06_ses-3 sub-07/sub-07_ses-3 sub-08/sub-08_ses-6 sub-09/sub-09_ses-7 sub-10/sub-10_ses-5 \
             sub-11/sub-11_ses-4 sub-12/sub-12_ses-7; do
      read -r id size < <(curl -fsS "$API?path=${s}_behavior%2Becephys.nwb" \
        | python3 -c 'import json,sys; r=json.load(sys.stdin)["results"][0]; print(r["asset_id"], r["size"])')
      fetch "https://api.dandiarchive.org/api/assets/$id/download/" "$OUT/$(basename "$s")_behavior+ecephys.nwb" "$size"
    done ;;
  way-eeg-gal)
    # figshare collection 988376: one article per participant, each holding P<n>.zip.
    OUT="$HOME/data/way-eeg-gal"; mkdir -p "$OUT"
    curl -fsS "https://api.figshare.com/v2/collections/988376/articles?page_size=50" \
      | python3 -c 'import json,sys; [print(a["id"]) for a in json.load(sys.stdin)]' | while read -r art; do
        curl -fsS "https://api.figshare.com/v2/articles/$art" \
          | python3 -c 'import json,sys; [print(f["download_url"], f["name"], f["size"]) for f in json.load(sys.stdin)["files"]]'
      done | while read -r url name size; do fetch "$url" "$OUT/$name" "$size"; done ;;
  *) echo "usage: bash hpc/fetch_data.sh ajile12|way-eeg-gal" >&2; exit 1 ;;
esac
echo "done: $OUT"
