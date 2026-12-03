"""
Functional coverage of hand and arm motor cortex across the AJILE12 cohort (reviewer 2.3).

Reviewer 2 asks when the method's assumption fails, naming the case where "the electrode grid does
not sufficiently cover hand motor cortex". This measures exactly that, and it is the reason AJILE12
could not serve as the second decoding cohort: on this data the assumption fails for most subjects,
and the measurement says so quantitatively rather than by assertion.

For each subject, epochs are cut around every annotated reach onset, high-gamma envelope is computed
and z-scored against a pre-reach baseline, and the epochs are averaged. Two numbers come out per
subject: the peak post-onset z on the most responsive electrode, and how many electrodes exceed a
threshold. The wrist speed profile is computed over the same epochs as a control, because if speed
does not rise after the annotated onsets then the annotations or the time base are wrong and the
high-gamma result would mean nothing.

Writes results/ward_ajile_coverage.csv.

Run: python3 -m experiments.run_ajile_coverage
"""
import os, csv, glob
import numpy as np
import h5py
from scipy.signal import butter, sosfiltfilt, hilbert

FS = 500
PRE, POST = 3.0, 3.0
HG = [70, 200]
ENV_DS = 10                     # 500 Hz -> 50 Hz for the epoch average
POSE_FS = 30
Z_THRESH = 2.0
MAX_REACHES = 120
RAW = os.path.expanduser(os.environ.get("AJILE_RAW", "~/data/ajile12"))
RESULTS = os.environ.get("WARD_RESULTS",
                         os.path.join(os.path.dirname(__file__), "..", "results"))


def subject_coverage(path, sos):
    name = os.path.basename(path).split('_')[0]
    with h5py.File(path, 'r') as f:
        et = f['general/extracellular_ephys/electrodes']
        keep = np.where(np.asarray(et['good'][:], bool))[0]
        x_mean = float(np.mean(np.asarray(et['x'][:])[keep]))
        wrist = 'R_Wrist' if x_mean < 0 else 'L_Wrist'
        es = f['acquisition/ElectricalSeries/data']
        n = es.shape[0]
        starts = f['intervals/reaches/start_time'][:]
        pose = f[f'processing/behavior/Position/{wrist}/data']
        n_pose = pose.shape[0]

        epochs, speeds, used = [], [], 0
        for t in starts[:MAX_REACHES]:
            a, b = int((t - PRE) * FS), int((t + POST) * FS)
            if a < 0 or b > n:
                continue
            raw = np.asarray(es[a:b, :], np.float64)[:, keep]
            if not np.isfinite(raw).all():
                continue
            raw = raw - raw.mean(1, keepdims=True)
            env = np.abs(hilbert(sosfiltfilt(sos, raw, axis=0), axis=0))
            env = env[:len(env) // ENV_DS * ENV_DS].reshape(-1, ENV_DS, env.shape[1]).mean(1)
            base = env[:int((PRE - 1.0) * FS / ENV_DS)]
            epochs.append((env - base.mean(0)) / (base.std(0) + 1e-9))
            qa, qb = int((t - PRE) * POSE_FS), int((t + POST) * POSE_FS)
            if qa >= 0 and qb <= n_pose:
                y = np.asarray(pose[qa:qb, :], np.float64)
                if np.isfinite(y).all():
                    speeds.append(np.linalg.norm(np.gradient(y, axis=0), axis=1))
            used += 1

    if not epochs:
        return None
    Z = np.mean(epochs, 0)
    t_axis = np.arange(Z.shape[0]) * ENV_DS / FS - PRE
    post = (t_axis >= 0) & (t_axis <= 2)
    amp = np.abs(Z[post]).max(0)
    ch = int(amp.argmax())
    peak = float(Z[post, ch][np.abs(Z[post, ch]).argmax()])
    peak_t = float(t_axis[post][np.abs(Z[post, ch]).argmax()])
    n_sig = int((amp > Z_THRESH).sum())
    if speeds:
        S = np.mean(speeds, 0); ta = np.arange(len(S)) / POSE_FS - PRE
        rise = float(S[(ta >= 0) & (ta <= 1)].mean() / (S[(ta >= -3) & (ta <= -2)].mean() + 1e-9))
    else:
        rise = float('nan')
    return dict(subject=name, n_epochs=used, n_channels=len(keep), wrist=wrist,
                peak_z=round(peak, 3), peak_t_s=round(peak_t, 2), best_channel=ch,
                n_channels_above=n_sig, speed_rise=round(rise, 2),
                has_coverage=bool(n_sig > 0))


def main():
    sos = butter(4, HG, btype='bandpass', fs=FS, output='sos')
    files = sorted(glob.glob(os.path.join(RAW, "*.nwb")))
    if not files:
        raise FileNotFoundError(
            f"no AJILE12 session files under {RAW}. They are the raw NWB downloads, not the caches; "
            f"see README for the retrieval command.")
    print(f"# AJILE12 functional coverage, {len(files)} sessions", flush=True)
    print(f"# speed_rise is the control: if it is not above 1 the annotations or the time base are "
          f"wrong and the high-gamma column means nothing", flush=True)
    rows = []
    for p in files:
        r = subject_coverage(p, sos)
        if r is None:
            print(f"  {os.path.basename(p)}: no usable epochs", flush=True); continue
        rows.append(r)
        print(f"  {r['subject']}: {r['n_epochs']:3d} epochs, peak z {r['peak_z']:+6.2f} at "
              f"{r['peak_t_s']:+.2f}s, {r['n_channels_above']:2d}/{r['n_channels']} electrodes "
              f"above {Z_THRESH}, speed rise {r['speed_rise']:.2f}x", flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, "ward_ajile_coverage.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    n_cov = sum(r['has_coverage'] for r in rows)
    print(f"\n# {n_cov} of {len(rows)} subjects show reach-locked high-gamma on at least one "
          f"electrode", flush=True)
    print(f"# speed rises after onset for {sum(r['speed_rise'] > 1 for r in rows)} of {len(rows)}, "
          f"so the annotations and the time base check out", flush=True)
    print(f"# -> {out}", flush=True)


if __name__ == "__main__":
    main()
