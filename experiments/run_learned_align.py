"""
Fixed correlation filter against learnable and nonlinear alignment heads (reviewer 1 point 5,
reviewer 2 point 2), plus the random-initialisation control that says whether the behavioural
supervision or the trainable capacity is doing the work.

Four heads, everything else held identical (same features, same shared TCN, same LOSO split, same
seeds, same fine-tuning budget):
    fixed      the published behaviour-supervised correlation filter, frozen
    learned    the same filter, now trained jointly with the decoder
    nonlinear  learned, plus a residual per-component band-mixing MLP, zero-initialised
    random     a trainable head from a random orthonormal start, no behavioural supervision

Both regimes are reported per head. The frozen-decoder column adapts ONLY the head; the
minimal-calibration column adapts the head and the decoder. One array task per head.
Writes results/ward_learned_align_<kind>.csv.

Run: python3 -m experiments.run_learned_align <task_id|kind>   (from ~/projects/ward/code)
"""
import sys, os, csv, time
import numpy as np

from core.run_xsubject_hd import SUBJECTS
from core.bttn_finger import set_preset
from core.learned_align import HEADS, raw_spectro, init_W, transfer
import core.run_xsubject_hd as H
import core.seq_decoder as S

PRESET, R, WIDTH, N_ENS, SEED = 'full', 4, 128, 3, 0
RESULTS = os.environ.get("WARD_RESULTS",
                        os.path.join(os.path.dirname(__file__), "..", "results"))


def run(kind):
    set_preset(PRESET)
    rng = np.random.default_rng(SEED)
    print(f"# ward learned-align head={kind} [{PRESET} R={R} D={5*R} w={WIDTH}] dev={S.DEV}", flush=True)

    data, W0 = {}, {}
    for c in SUBJECTS:
        data[c] = raw_spectro(c)
        W0[c] = init_W(c, kind, R, rng)
        print(f"  {c}: spectro {data[c][0].shape}  head {W0[c].shape}", flush=True)
    n_bands = data[SUBJECTS[0]][0].shape[1]

    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"ward_learned_align_{kind}.csv"); rows = []
    for tgt in SUBJECTS:
        t0 = time.time()
        zs, ft = transfer(tgt, data, W0, n_bands, kind, SUBJECTS, width=WIDTH, n_ens=N_ENS)
        rows.append(dict(head=kind, target=tgt, xsub_zs=round(zs, 4), xsub_ft=round(ft, 4)))
        print(f"  {tgt}: frozen-decoder={zs:.4f}  minimal-calibration={ft:.4f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"# [{kind}] MEAN frozen-decoder={np.mean([r['xsub_zs'] for r in rows]):.4f}  "
          f"minimal-calibration={np.mean([r['xsub_ft'] for r in rows]):.4f}  -> {out}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SLURM_ARRAY_TASK_ID", "0")
    run(a if a in HEADS else HEADS[int(a)])
