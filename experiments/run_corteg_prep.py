"""
Build the CORTEG-format Stanford inputs under our split (reviewer 1, point 3, stage 1 of 3).
Writes one <subject>_features.pkl plus one <subject>_electrode_loc.mat per subject, and a
split_manifest.json recording the realised window counts and the exact validation ratio their
tail split needs in order to reproduce our 65 / 15 / 20 boundaries.

Run: python3 -m experiments.run_corteg_prep <out_dir> [subject ...]
"""
import sys, os, json
from core.corteg_prep import build_all

ALL9 = ['bp', 'cc', 'ht', 'jc', 'jp', 'mv', 'wc', 'wm', 'zt']


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
        "~/data/corteg_stanford_ourprotocol")
    subjects = sys.argv[2:] or ALL9
    print(f"# CORTEG-format build under our split -> {out_dir}", flush=True)
    print(f"# subjects: {' '.join(subjects)}", flush=True)
    meta = build_all(subjects, out_dir)
    ratios = [m['val_ratio'] for m in meta]
    print(f"# realised validation ratios: min {min(ratios):.4f} max {max(ratios):.4f} "
          f"mean {sum(ratios)/len(ratios):.4f}  (target 0.1875 = 15/80)", flush=True)
    for m in meta:
        print(f"#   {m['subject']}: {m['n_channels']} ch, "
              f"{m['n_train']}/{m['n_val']}/{m['n_test']} windows", flush=True)
    print(f"# -> {os.path.join(out_dir, 'split_manifest.json')}", flush=True)


if __name__ == "__main__":
    main()
