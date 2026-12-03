"""
Build compact per-subject caches from AJILE12, the independent second cohort (reviewers 1.2, 3.1).

Why this dataset. BCI Competition IV dataset 4 is a subset of the same Stanford library, so it is
not an independent cohort and cannot answer the question. AJILE12 can: twelve patients, 64 to 126
electrodes each, grids that correspond across patients no better than Stanford's, electrode
positions in a common frame, and a continuous behavioural trace. It also changes the task, which is
the point. The claim under test is that behaviour-supervised alignment is dataset-agnostic, so the
supervision moves from five-finger flexion to two-dimensional wrist trajectory and everything else
about the method stays where it is.

What this produces. The raw session files are 8 to 20 GB each and mostly contain a sleeping patient,
so nothing downstream should ever touch them. For each subject this writes ONE .npz holding the
band-power features and the wrist trajectory over the annotated movement segments only, plus the
electrode coordinates and the segment boundaries. The raw NWB files are then dead weight, but nothing here
deletes them: that is a separate step, taken only after the caches are verified.

Design decisions worth knowing when reading the numbers later:
  segments   each annotated reach, widened by PAD_S seconds on both sides, so the decoder sees the
             approach and the return rather than only the peak. Filtering happens on a further
             FILT_PAD_S of context that is then trimmed, so no segment carries a filter edge.
  channels   only electrodes the dataset itself flags `good`; grids still differ in size and
             position across subjects, which is the setting the method exists for.
  target     the wrist CONTRALATERAL to the implanted hemisphere, taken from the sign of the mean
             electrode x coordinate. Decoding the ipsilateral arm would be a different claim.
  rate       everything lands at the pose rate, 30 Hz. The ECoG is 500 Hz and the pose is 30 Hz, and
             resampling behaviour up to meet the neural data would invent motion that was not
             measured.
"""
import os, json
import numpy as np
import h5py
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.stats import zscore

FS_ECOG = 500
FS_POSE = 30
N_BANDS = 24
F_LO, F_HI = 2.0, 200.0            # the recordings are 250 Hz lowpass filtered
PAD_S = 3.0                        # widen each annotated reach by this much on both sides
FILT_PAD_S = 2.0                   # extra context for filtering only, trimmed off afterwards
# Usability is judged on the movement data that actually SURVIVES extraction, not on the raw reach
# count. Overlapping reaches merge into one segment and untracked stretches are dropped, so the two
# numbers disagree: sub-01 has 190 reaches but 6.2 usable minutes, sub-02 has 82 reaches and 8.9.
MIN_MINUTES = 5.0
MIN_SEGMENTS = 20
KEYPOINTS = ('L_Wrist', 'R_Wrist')

RAW = os.path.expanduser(os.environ.get("AJILE_RAW", "~/data/ajile12"))
CACHE = os.path.expanduser(os.environ.get("AJILE_CACHE", "~/data/ajile12_cache"))


def _bands():
    e = np.logspace(np.log10(F_LO), np.log10(F_HI), N_BANDS + 1)
    return [[e[i], e[i + 1]] for i in range(N_BANDS)]


def subject_files():
    return sorted(f for f in os.listdir(RAW) if f.endswith('.nwb'))


def _hemisphere_wrist(x_coords):
    """Contralateral wrist for the implanted hemisphere. Negative x is the left hemisphere, whose
    contralateral limb is the right arm."""
    return 'R_Wrist' if float(np.mean(x_coords)) < 0 else 'L_Wrist'


def _segments_from_reaches(start, stop, n_ecog_s):
    """(t0, t1) in seconds for each widened reach, clipped to the recording and merged if they
    overlap after widening."""
    segs = []
    for a, b in zip(start, stop):
        t0, t1 = max(0.0, a - PAD_S), min(n_ecog_s, b + PAD_S)
        if t1 - t0 < 1.0:
            continue
        if segs and t0 <= segs[-1][1]:
            segs[-1] = (segs[-1][0], max(segs[-1][1], t1))
        else:
            segs.append((t0, t1))
    return segs


def build_subject(path, out_dir):
    name = os.path.basename(path).split('_')[0]
    with h5py.File(path, 'r') as f:
        et = f['general/extracellular_ephys/electrodes']
        good = np.asarray(et['good'][:], bool)
        xyz = np.stack([et['x'][:], et['y'][:], et['z'][:]], 1).astype(np.float32)
        keep = np.where(good)[0]
        if keep.size == 0:
            raise ValueError(f"{name}: no channels flagged good")
        xyz = xyz[keep]

        es = f['acquisition/ElectricalSeries/data']
        n_samp = es.shape[0]
        n_ecog_s = n_samp / FS_ECOG

        rc = f['intervals/reaches']
        r_start, r_stop = rc['start_time'][:], rc['stop_time'][:]
        n_reach = len(r_start)

        wrist_key = _hemisphere_wrist(xyz[:, 0])
        pose = f[f'processing/behavior/Position/{wrist_key}/data']
        n_pose = pose.shape[0]

        segs = _segments_from_reaches(r_start, r_stop, n_ecog_s)
        sos = [butter(4, b, btype='bandpass', fs=FS_ECOG, output='sos') for b in _bands()]

        feats, targs, bounds = [], [], []
        n_gap = n_untracked = 0
        for (t0, t1) in segs:
            p0 = max(0, int((t0 - FILT_PAD_S) * FS_ECOG))
            p1 = min(n_samp, int((t1 + FILT_PAD_S) * FS_ECOG))
            i0, i1 = int(t0 * FS_ECOG), int(t1 * FS_ECOG)
            if i1 - i0 < FS_ECOG:
                continue
            raw = np.asarray(es[p0:p1, :], np.float64)[:, keep]
            if not np.isfinite(raw).all():
                n_gap += 1
                continue                                          # recording gap, no signal here
            raw = raw - raw.mean(axis=1, keepdims=True)          # common average reference
            # pose sample indices this segment maps onto, which fixes the output grid
            q0, q1 = int(round(t0 * FS_POSE)), int(round(t1 * FS_POSE))
            q1 = min(q1, n_pose)
            if q1 - q0 < FS_POSE:
                continue
            y = np.asarray(pose[q0:q1, :], np.float64)
            if not np.isfinite(y).all():
                n_untracked += 1
                continue                                          # occluded or untracked stretch
            # sample the envelope at the exact ECoG index of each pose frame
            idx = np.clip(((np.arange(q0, q1) / FS_POSE) * FS_ECOG).astype(int) - p0,
                          0, raw.shape[0] - 1)
            F = np.empty((len(idx), raw.shape[1], N_BANDS), np.float32)
            for bi, s in enumerate(sos):
                env = np.abs(hilbert(sosfiltfilt(s, raw, axis=0), axis=0))
                F[:, :, bi] = env[idx]
            feats.append(F)
            targs.append(y.astype(np.float32))
            bounds.append((t0, t1, len(idx)))

        if not feats:
            raise ValueError(f"{name}: no usable segments")

        X = np.concatenate(feats, 0)
        Y = np.concatenate(targs, 0)
        lens = np.array([b[2] for b in bounds], np.int64)

    if not (np.isfinite(X).all() and np.isfinite(Y).all()):
        raise ValueError(f"{name}: non-finite values survived segment filtering")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"{name}.npz")
    np.savez_compressed(out, X=X, Y=Y, xyz=xyz, seg_lens=lens,
                        seg_times=np.array([(b[0], b[1]) for b in bounds], np.float64),
                        wrist=wrist_key, n_reaches=n_reach, fs=FS_POSE)
    return dict(subject=name, n_channels=int(X.shape[1]), n_bands=int(X.shape[2]),
                n_frames=int(X.shape[0]), n_segments=int(len(lens)), n_reaches=int(n_reach),
                dropped_ecog_gap=int(n_gap), dropped_untracked=int(n_untracked),
                wrist=wrist_key, minutes=round(X.shape[0] / FS_POSE / 60, 2),
                usable=bool(X.shape[0] / FS_POSE / 60 >= MIN_MINUTES and len(lens) >= MIN_SEGMENTS))


def build_all(out_dir=None):
    out_dir = out_dir or CACHE
    meta = []
    for fn in subject_files():
        p = os.path.join(RAW, fn)
        try:
            m = build_subject(p, out_dir)
        except Exception as e:
            print(f"  [skip] {fn}: {e}", flush=True)
            continue
        meta.append(m)
        print(f"  {m['subject']}: {m['n_channels']} ch, {m['n_segments']} segments, "
              f"{m['n_frames']} frames ({m['minutes']} min), wrist={m['wrist']}, "
              f"reaches={m['n_reaches']}, usable={m['usable']}"
              + (f", dropped {m['dropped_ecog_gap']} for ECoG gaps" if m['dropped_ecog_gap'] else "")
              + (f", {m['dropped_untracked']} untracked" if m['dropped_untracked'] else ""), flush=True)
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(dict(fs=FS_POSE, n_bands=N_BANDS, f_lo=F_LO, f_hi=F_HI, pad_s=PAD_S,
                       min_minutes=MIN_MINUTES, min_segments=MIN_SEGMENTS, subjects=meta),
                  f, indent=2)
    return meta
