"""
Are the shared components homologous across subjects, or just each subject's own supervised
projection? Reviewer 1 (point 7) asks for quantitative clustering metrics; reviewer 2 (point 3) asks
for evidence that a component labelled "index finger" in one patient means the same thing in another.
This runner answers both with held-out numbers and a matched null.

Every signature is computed on the TEST slice, which no filter and no decoder ever saw, so none of
this is circular. Each component gets two descriptions:
  functional  its correlation with each of the five flexion traces, per frequency band (5 x bands);
  anatomical  the filter-weighted centroid of its electrodes in MNI coordinates.

Metrics, all across subjects, never within one:
  retrieval   given a component in subject A, is the closest component in subject B the same finger?
  silhouette  pooled components, finger identity as the label, correlation distance;
  ARI         k-means (k=5) on the pooled signatures against finger identity;
  anatomy     same-finger centroid distance vs different-finger, with a permutation test.

The null is the permuted control the paper already uses: rebuild each subject's filters against
independently shuffled finger labels. A supervised projection with no shared axis still denoises,
so it keeps within-subject structure; if the metrics survive there too, the components are not
carrying cross-subject correspondence. Writes results/ward_component_metrics.csv.

Run: python3 -m experiments.run_component_metrics   (from ~/projects/ward/code)
"""
import os, csv, itertools
import numpy as np
import scipy.io as sio
from scipy.stats import zscore, pearsonr
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

from core.run_xsubject_hd import load, spatial_filters, SUBJECTS, DATA, norm, ds
from core.bttn_finger import aligned_TCB, set_preset
import core.run_xsubject_hd as H

PRESET, R = 'full', 4
SEED = 0
N_PERM = 10000
RESULTS = os.environ.get("WARD_RESULTS",
                        os.path.join(os.path.dirname(__file__), "..", "results"))


def locs_of(c):
    """electrode MNI coordinates (n_ch, 3) for one subject."""
    return np.asarray(sio.loadmat(DATA.format(c=c))['locs'], np.float64)


def finger_labels(n_comp, r=R):
    """component k was built for finger k // r (5 fingers x r filters, in that order)."""
    return np.array([k // r for k in range(n_comp)])


def signatures(c, Wf):
    """(n_comp, 5 * bands) functional signature on the TEST slice, plus the MNI centroids."""
    F, Y = aligned_TCB(c, Wf)                      # (T, comps, bands), (T, 5)
    n = len(F); te = int(0.8 * n)
    F, Y = F[te:], Y[te:]                          # held out from filters and decoder alike
    Yz = zscore(Y, axis=0)
    n_comp, n_bands = F.shape[1], F.shape[2]
    sig = np.zeros((n_comp, 5 * n_bands))
    for k in range(n_comp):
        Fk = zscore(F[:, k, :], axis=0)            # (T, bands)
        for b in range(n_bands):
            for f in range(5):
                sig[k, f * n_bands + b] = pearsonr(Fk[:, b], Yz[:, f])[0]
    sig = np.nan_to_num(sig)
    sig /= (np.linalg.norm(sig, axis=1, keepdims=True) + 1e-9)

    L = locs_of(c)[:Wf.shape[0]]
    w = np.abs(Wf)                                  # (n_ch, n_comp)
    cen = (w.T @ L) / (w.sum(0)[:, None] + 1e-9)    # (n_comp, 3)
    return sig, cen


def build(shuffle=False, rng=None):
    """per-subject filters + signatures. shuffle=True permutes each subject's finger labels
    independently, which destroys the shared axis while keeping the supervision."""
    out = {}
    for c in SUBJECTS:
        x, y = load(c); te = int(0.8 * len(x))
        yy = y[:te]
        if shuffle:
            yy = yy[:, rng.permutation(5)]
        Wf = spatial_filters(x[:te], yy, R)
        out[c] = signatures(c, Wf)
    return out


def retrieval(sig, lab):
    """cross-subject nearest-neighbour finger retrieval. For each component of each subject, the
    closest component in each OTHER subject; scored by whether the finger matches. Chance = 1/5."""
    hits = tot = 0
    for a, b in itertools.permutations(SUBJECTS, 2):
        Sa, Sb = sig[a], sig[b]
        Dm = Sa @ Sb.T                              # unit-norm signatures -> cosine similarity
        nn = Dm.argmax(1)
        hits += int((lab[b][nn] == lab[a]).sum()); tot += len(nn)
    return hits / tot, tot


def pooled(sig):
    X = np.concatenate([sig[c] for c in SUBJECTS], 0)
    lab = np.concatenate([finger_labels(sig[c].shape[0]) for c in SUBJECTS])
    subj = np.concatenate([[c] * sig[c].shape[0] for c in SUBJECTS])
    return X, lab, subj


def anatomy(cen, rng):
    """same-finger vs different-finger cross-subject centroid distance, with a label-permutation
    test. Subjects are in a common MNI frame, so these distances are comparable."""
    same, diff = [], []
    for a, b in itertools.combinations(SUBJECTS, 2):
        Ca, Cb = cen[a], cen[b]
        la, lb = finger_labels(len(Ca)), finger_labels(len(Cb))
        for i in range(len(Ca)):
            for j in range(len(Cb)):
                d = float(np.linalg.norm(Ca[i] - Cb[j]))
                (same if la[i] == lb[j] else diff).append(d)
    same, diff = np.array(same), np.array(diff)
    obs = diff.mean() - same.mean()
    all_d = np.concatenate([same, diff]); n_s = len(same)
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        p = rng.permutation(all_d)
        null[i] = p[n_s:].mean() - p[:n_s].mean()
    p_val = float((np.sum(null >= obs) + 1) / (N_PERM + 1))
    return same.mean(), diff.mean(), obs, p_val


def evaluate(tag, sig, cen, rng):
    lab_by_subj = {c: finger_labels(sig[c].shape[0]) for c in SUBJECTS}
    acc, n = retrieval(sig, lab_by_subj)
    X, lab, subj = pooled(sig)
    sil = float(silhouette_score(X, lab, metric='correlation'))
    km = KMeans(n_clusters=5, n_init=20, random_state=SEED).fit(X)
    ari = float(adjusted_rand_score(lab, km.labels_))
    ari_subj = float(adjusted_rand_score(subj, km.labels_))
    s_m, d_m, gap, p_anat = anatomy(cen, rng)
    print(f"# [{tag}] retrieval={acc:.4f} (n={n}, chance=0.2000)  silhouette={sil:.4f}  "
          f"ARI_finger={ari:.4f}  ARI_subject={ari_subj:.4f}", flush=True)
    print(f"# [{tag}] MNI centroid distance: same-finger {s_m:.1f} mm, different-finger {d_m:.1f} mm, "
          f"gap {gap:.2f} mm, permutation p={p_anat:.4f}", flush=True)
    return dict(condition=tag, retrieval_acc=round(acc, 4), retrieval_n=n, chance=0.2,
                silhouette=round(sil, 4), ari_finger=round(ari, 4), ari_subject=round(ari_subj, 4),
                mni_same_mm=round(s_m, 2), mni_diff_mm=round(d_m, 2),
                mni_gap_mm=round(gap, 3), mni_perm_p=round(p_anat, 5))


def main():
    set_preset(PRESET)
    rng = np.random.default_rng(SEED)
    print(f"# ward component homology [{PRESET} R={R} -> D={5*R}] on the held-out test slice", flush=True)
    rows = []
    sig_c, cen_c = {}, {}
    for tag, shuf in [("shared", False), ("permuted-labels", True)]:
        built = build(shuffle=shuf, rng=np.random.default_rng(SEED + 1))
        sig = {c: built[c][0] for c in SUBJECTS}; cen = {c: built[c][1] for c in SUBJECTS}
        rows.append(evaluate(tag, sig, cen, rng))
        if not shuf:
            sig_c, cen_c = sig, cen
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, "ward_component_metrics.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    np.savez(os.path.join(RESULTS, "ward_component_signatures.npz"),
             **{f"sig_{c}": sig_c[c] for c in SUBJECTS},
             **{f"cen_{c}": cen_c[c] for c in SUBJECTS})
    print(f"# -> {out}", flush=True)


if __name__ == "__main__":
    main()
