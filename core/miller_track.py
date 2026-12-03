"""
The continuous cursor-tracking tasks from Kai Miller's ECoG library, as the independent second
cohort (reviewers 1.2, 3.1).

Why these, after two dead ends. AJILE12 has genuinely mismatched grids but no motor coverage in most
subjects, so nothing decodes there at all. WAY-EEG-GAL has coverage and clean continuous kinematics
but a shared montage, so its grid mismatch had to be simulated and turned out not to be the
phenomenon the method addresses. `mouse_track` and `joystick_track` are the first cohort that is all
three at once: independent patients, a continuous behavioural trace, and grids that differ because
placement was clinical.

They come from the same library as the fingerflex recordings, on the same amplifiers at 1 kHz with
electrodes registered the same way, which is what makes the comparison to the main result readable
rather than confounded by acquisition. The four patients are fp, gf, rh and rr, and NONE of them
appear in the nine fingerflex subjects, so the cohort is independent.

Two things differ from the main experiment and both are stated in the response:
  target   a two-dimensional cursor trajectory, so the component space is D = 2R rather than 5R;
  size     four patients rather than seven, which is thin for leave-one-subject-out and limits what
           a null result here could be taken to mean. The two tasks give eight patient-task
           datasets over those four people.
"""
import os, zipfile
import numpy as np
import scipy.io as sio
from scipy.stats import zscore

import core.run_xsubject_hd as H
from core.run_xsubject_hd import norm, ds

FS = 1000
SUBJECTS = ['fp', 'gf', 'rh', 'rr']
TASKS = {'mouse': 'mouse_track', 'joystick': 'joystick_track'}
RAW = os.path.expanduser(os.environ.get("MILLER_RAW", "~/data/miller-ecog-library"))
CACHE = os.path.expanduser(os.environ.get("MILLER_CACHE", "~/data/miller-ecog-library/unpacked"))


def ensure_unpacked(task):
    """Unpack one task archive once; the archives are small enough to keep expanded."""
    folder = TASKS[task]
    dest = os.path.join(CACHE, folder)
    if os.path.isdir(os.path.join(dest, 'data')):
        return dest
    z = os.path.join(RAW, f"{folder}.zip")
    if not os.path.exists(z):
        raise FileNotFoundError(
            f"{z} not found. Fetch it from the Stanford Digital Repository:\n"
            f"  curl -fsSL -o {z} https://stacks.stanford.edu/file/druid:zk881ps0522/{folder}.zip")
    os.makedirs(CACHE, exist_ok=True)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(CACHE)
    return dest


def load(subject, task):
    """(T, channels) signal, (T, 2) cursor trajectory, (channels, 3) electrode coordinates."""
    root = ensure_unpacked(task)
    suffix = 'mouse' if task == 'mouse' else 'joystick'
    d = sio.loadmat(os.path.join(root, 'data', f"{subject}_{suffix}.mat"))
    x = np.asarray(d['data'], np.float32)
    y = np.stack([np.asarray(d['CursorPosX'], np.float64).ravel(),
                  np.asarray(d['CursorPosY'], np.float64).ravel()], 1)
    locs = np.asarray(d['electrodes'], np.float32)
    n = min(len(x), len(y))
    return x[:n], y[:n].astype(np.float32), locs


def aligned_seq(x, y, Wf, train_frac=0.8):
    """(D*bands, T) aligned sequence and (2, T) target, z-scored on training frames only.

    This mirrors the Stanford path exactly; it takes arrays rather than a subject code because these
    recordings live in a different archive layout."""
    F = H.spec(norm(x))                                        # (T, ch, bands)
    F = np.einsum('ck,tcf->tkf', Wf, F, optimize=True).astype(np.float32)
    Y = ds(y).astype(np.float32)
    n = min(len(F), len(Y)); F, Y = F[:n], Y[:n]
    tr = int(train_frac * n)
    m = F[:tr].mean(0, keepdims=True); s = F[:tr].std(0, keepdims=True) + 1e-6
    F = ((F - m) / s).astype(np.float32)
    return F.reshape(len(F), -1).T.astype(np.float32), Y.T.astype(np.float32)


def first_k_seq(x, y, keep=48, train_frac=0.8):
    """No-correspondence baseline: the first `keep` channels by index.

    Unlike the EEG cohort, this IS a valid control here. These are clinically placed subdural grids,
    so channel index carries no cross-subject meaning and selecting by index destroys correspondence
    exactly as it does in the paper's first-43 arm."""
    F = H.spec(norm(x[:, :keep]))
    Y = ds(y).astype(np.float32)
    n = min(len(F), len(Y)); F, Y = F[:n], Y[:n]
    tr = int(train_frac * n)
    m = F[:tr].mean(0, keepdims=True); s = F[:tr].std(0, keepdims=True) + 1e-6
    F = ((F - m) / s).astype(np.float32)
    return F.reshape(len(F), -1).T.astype(np.float32), Y.T.astype(np.float32)


def channel_counts(task):
    return {c: load(c, task)[0].shape[1] for c in SUBJECTS}
