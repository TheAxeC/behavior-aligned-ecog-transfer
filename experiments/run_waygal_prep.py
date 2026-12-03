"""
Build the WAY-EEG-GAL per-participant caches (reviewers 1.2, 3.1).

Unpacks each participant archive, band-powers the EEG over the assigned electrode subset, and caches
the trials with the 3D hand trajectory. The archives stay on disk; the caches are what everything
downstream reads.

Run: python3 -m experiments.run_waygal_prep [out_dir] [work_dir]
"""
import sys, os
from core.waygal_prep import build_all, CACHE, SUBSET_RANGE, MIN_TRIALS


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else CACHE
    work = sys.argv[2] if len(sys.argv) > 2 else None
    print(f"# WAY-EEG-GAL cache build -> {out}", flush=True)
    print(f"# each participant keeps a different {SUBSET_RANGE[0]} to {SUBSET_RANGE[1]} of the 32 "
          f"electrodes, so the montage stops corresponding across participants", flush=True)
    meta = build_all(out, work)
    ok = [m for m in meta if m['n_segments'] >= MIN_TRIALS]
    if ok:
        tot = sum(m['minutes'] for m in ok)
        print(f"\n# {len(ok)} participants usable, {tot:.1f} min total, "
              f"{tot/len(ok):.1f} min each", flush=True)
        print(f"# electrode counts: {sorted(m['n_channels'] for m in ok)}", flush=True)


if __name__ == "__main__":
    main()
