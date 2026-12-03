"""
Build the AJILE12 per-subject caches, then report what is usable (reviewers 1.2, 3.1).

Reduces each 8-20 GB session file to one compact .npz of band-power features and wrist trajectory
over the annotated movement segments. After this runs the raw NWB files are dead weight, but
deleting them is a separate step, taken only once the caches are verified.

Run: python3 -m experiments.run_ajile_prep [out_dir]
"""
import sys, os
from core.ajile_prep import build_all, CACHE, MIN_MINUTES, MIN_SEGMENTS


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else CACHE
    print(f"# AJILE12 cache build -> {out}", flush=True)
    meta = build_all(out)
    usable = [m for m in meta if m['usable']]
    print(f"\n# {len(meta)} subjects built, {len(usable)} with at least {MIN_MINUTES} min "
          f"and {MIN_SEGMENTS} segments of usable movement", flush=True)
    if usable:
        tot = sum(m['minutes'] for m in usable)
        print(f"# usable cohort: {' '.join(m['subject'] for m in usable)}", flush=True)
        print(f"# movement data: {tot:.1f} min total, "
              f"{tot/len(usable):.1f} min per subject on average", flush=True)
        print(f"# channel counts: {sorted(m['n_channels'] for m in usable)}", flush=True)


if __name__ == "__main__":
    main()
