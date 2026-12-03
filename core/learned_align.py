"""
Learnable alignment heads, so the fixed correlation filter can be measured against the thing it is
accused of being worse than. Reviewer 1 (point 5) argues a fixed linear filter caps capacity and
cannot express nonlinear reorganisation; reviewer 2 (point 2) asks which part of the gain is the
cross-subject behavioural correspondence and which is supervised denoising or the fine-tuning
protocol. Both are answered by keeping everything else identical and swapping only the head.

Architecture, unchanged in shape from the paper: a PRIVATE per-subject head maps that subject's own
electrodes onto D shared component channels, and a SHARED decoder reads the component space. What
varies is the head:

  fixed      the published method: W is the behaviour-supervised correlation filter, frozen.
  learned    same W, same behaviour-supervised initialisation, now trained with the decoder.
  nonlinear  learned W plus a residual per-component band-mixing MLP (grouped 1x1 convolutions,
             zero-initialised on the second layer, so training starts exactly at the linear
             solution and any gain is attributable to the added capacity).
  random     the learned head from a random orthonormal initialisation, with no behavioural
             supervision at all. This is the control that matters: if a trainable head recovers the
             same accuracy from a random start, the behavioural correspondence was never the
             mechanism and the paper's central claim would be wrong.

The two transfer regimes are kept separable, which is also reviewer 2's point 1: in the
frozen-decoder regime ONLY the target head sees target labels; in the minimal-calibration regime the
decoder is unfrozen too. The paper's frozen-decoder number was never label-free and this makes the
distinction mechanical rather than a matter of wording.
"""
import time
import numpy as np
import torch, torch.nn as nn
from scipy.ndimage import gaussian_filter1d

from core.run_xsubject_hd import load, norm, ds, spatial_filters
from core.bttn_finger import DEV
from core.seq_decoder import TCN, mcorr, corr_loss, SEG, SMOOTH, PATIENCE, BATCH
import core.run_xsubject_hd as H

MAX_EPOCH = 120
HEADS = ('fixed', 'learned', 'nonlinear', 'random')


def raw_spectro(c, train_frac=0.8):
    """(ch, bands, T) spectro tensor, z-scored per channel and band on TRAIN frames only, plus the
    (5, T) target. This is the head's input: no projection has happened yet."""
    x, y = load(c)
    F = H.spec(norm(x))                                  # (T, ch, bands)
    Y = ds(y).astype(np.float32)
    n = min(len(F), len(Y)); F, Y = F[:n], Y[:n]
    tr = int(train_frac * n)
    m = F[:tr].mean(0, keepdims=True); s = F[:tr].std(0, keepdims=True) + 1e-6
    F = ((F - m) / s).astype(np.float32)
    return np.transpose(F, (1, 2, 0)).copy(), Y.T.astype(np.float32)


def init_W(c, kind, R, rng):
    """(ch, D) head initialisation. Behaviour-supervised for every kind except 'random'."""
    x, y = load(c); te = int(0.8 * len(x))
    if kind == 'random':
        n_ch = x.shape[1]; D = 5 * R
        A = rng.standard_normal((n_ch, D))
        Q, _ = np.linalg.qr(A)                            # orthonormal columns, no supervision
        return Q[:, :D].astype(np.float32)
    return spatial_filters(x[:te], y[:te], R).astype(np.float32)


class AlignHead(nn.Module):
    """private per-subject projection onto the shared component space."""

    def __init__(self, W0, n_bands, kind='fixed'):
        super().__init__()
        n_ch, D = W0.shape
        self.D, self.n_bands, self.kind = D, n_bands, kind
        self.W = nn.Parameter(torch.tensor(W0), requires_grad=(kind != 'fixed'))
        # The normalisation stands in for the published pipeline's train-split z-scoring of the
        # projected features. Under the fixed head its affine terms are frozen too, so that head
        # has NO trainable parameter and the frozen-decoder column reproduces the paper's protocol
        # rather than quietly adapting a scale on the target.
        self.bn = nn.BatchNorm1d(D * n_bands)
        if kind == 'fixed':
            self.bn.weight.requires_grad_(False); self.bn.bias.requires_grad_(False)
        if kind == 'nonlinear':
            # grouped 1x1 convolutions: each component mixes its own bands only, so a component
            # stays one component and the interpretability argument survives the extra capacity.
            self.mix1 = nn.Conv1d(D * n_bands, D * n_bands, 1, groups=D)
            self.mix2 = nn.Conv1d(D * n_bands, D * n_bands, 1, groups=D)
            nn.init.zeros_(self.mix2.weight); nn.init.zeros_(self.mix2.bias)
        else:
            self.mix1 = self.mix2 = None

    def forward(self, F):
        # F: (B, ch, bands, T) -> (B, D * bands, T)
        z = torch.einsum('bcft,cd->bdft', F, self.W)
        z = z.reshape(z.shape[0], self.D * self.n_bands, z.shape[-1])
        z = self.bn(z)
        if self.mix2 is not None:
            z = z + self.mix2(torch.nn.functional.gelu(self.mix1(z)))
        return z


class HeadDecoder(nn.Module):
    """one private head + the shared decoder, so a forward pass is end to end."""

    def __init__(self, head, decoder):
        super().__init__()
        self.head, self.decoder = head, decoder

    def forward(self, F):
        return self.decoder(self.head(F))


def _segments(F, Y, seg=SEG, stride=None):
    stride = stride or seg // 2; T = F.shape[-1]
    idx = list(range(0, max(1, T - seg + 1), stride))
    xs = np.stack([F[:, :, i:i + seg] for i in idx])
    ys = np.stack([Y[:, i:i + seg] for i in idx])
    return xs.astype(np.float32), ys.astype(np.float32)


def _norm_stats(Ys):
    A = np.concatenate(Ys, axis=1)
    return A.mean(1, keepdims=True), A.std(1, keepdims=True) + 1e-6


def _predict(model, F, Ym, Ys):
    model.eval()
    with torch.no_grad():
        p = model(torch.tensor(F[None], device=DEV))[0].cpu().numpy()
    return gaussian_filter1d((p * Ys + Ym).T, SMOOTH, axis=0)


def _fit(models, Fs, Ys, val_model, Fva, Yva, Ym, Ysd, params, epochs, lr, patience=PATIENCE):
    """train the given parameters on the given (head, sequence) pairs; early-stop on the target's
    validation correlation. models[i] pairs with Fs[i]/Ys[i]; val_model reads the target's head."""
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mse = nn.MSELoss()
    segs = [_segments(F, (Y - Ym) / Ysd) for F, Y in zip(Fs, Ys)]
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        for m in models: m.train()
        order = [(i, j) for i, s in enumerate(segs) for j in range(len(s[0]))]
        np.random.shuffle(order)
        for b0 in range(0, len(order), BATCH):
            chunk = order[b0:b0 + BATCH]
            opt.zero_grad()
            for i in sorted({i for i, _ in chunk}):
                js = [j for k, j in chunk if k == i]
                xb = torch.tensor(segs[i][0][js], device=DEV)
                yb = torch.tensor(segs[i][1][js], device=DEV)
                pr = models[i](xb)
                ((mse(pr, yb) + 0.5 * corr_loss(pr, yb)) * len(js) / len(chunk)).backward()
            opt.step()
        sched.step()
        pv = _predict(val_model, Fva, Ym, Ysd)
        c = mcorr(Yva.T, pv)
        if c > best + 1e-4:
            best, bad = c, 0
            best_state = [{k: v.clone() for k, v in m.state_dict().items()} for m in models + [val_model]]
        else:
            bad += 1
            if bad >= patience: break
    if best_state is not None:
        for m, st in zip(models + [val_model], best_state): m.load_state_dict(st)
    return best


def _clone(m):
    return {k: v.clone() for k, v in m.state_dict().items()}


def transfer(tgt, data, W0, n_bands, kind, subjects, width=128, n_ens=3,
             ft_epochs=40, ft_lr=5e-4, head_lr=2e-3, verbose=True):
    """One LOSO target under one head kind. Returns the two regimes' mean-over-fingers r.

    frozen-decoder       donor-pretrain, then adapt ONLY the target head on the target's train
                         slice with the decoder frozen. For the fixed head nothing is trainable,
                         so this reproduces the published frozen-decoder protocol exactly.
    minimal-calibration  donor-pretrain, then fine-tune the target head AND the decoder.
    """
    donors = [c for c in subjects if c != tgt]
    Ft, Yt_all = data[tgt]
    T = Ft.shape[-1]; va, te = int(.65 * T), int(.8 * T)
    Ftr, Ytr = Ft[:, :, :va], Yt_all[:, :va]
    Fva, Yva = Ft[:, :, va:te], Yt_all[:, va:te]
    Fte, Yte = Ft[:, :, te:], Yt_all[:, te:]
    D = W0[tgt].shape[1]

    zs_preds, ft_preds = [], []
    for sd in range(n_ens):
        torch.manual_seed(sd)
        dec = TCN(D * n_bands, width=width).to(DEV)
        heads = {c: AlignHead(W0[c], n_bands, kind=kind).to(DEV) for c in subjects}
        don_models = [HeadDecoder(heads[c], dec).to(DEV) for c in donors]
        tgt_model = HeadDecoder(heads[tgt], dec).to(DEV)

        Ym, Ysd = _norm_stats([data[c][1] for c in donors])
        pre_params = list(dec.parameters()) + [p for c in donors for p in heads[c].parameters()
                                               if p.requires_grad]
        t0 = time.time()
        bv = _fit(don_models, [data[c][0] for c in donors], [data[c][1] for c in donors],
                  tgt_model, Fva, Yva, Ym, Ysd, pre_params, MAX_EPOCH, lr=head_lr)
        pre_state = (_clone(dec), _clone(heads[tgt]))

        # --- frozen decoder: only the target head may move -----------------------------------
        Ymt, Ysdt = _norm_stats([Ytr])
        head_params = [p for p in heads[tgt].parameters() if p.requires_grad]
        if head_params:
            for p in dec.parameters(): p.requires_grad_(False)
            _fit([tgt_model], [Ftr], [Ytr], tgt_model, Fva, Yva, Ymt, Ysdt,
                 head_params, ft_epochs, lr=head_lr)
            for p in dec.parameters(): p.requires_grad_(True)
            zs_preds.append(_predict(tgt_model, Fte, Ymt, Ysdt))
        else:
            zs_preds.append(_predict(tgt_model, Fte, Ym, Ysd))

        # --- minimal calibration: head and decoder, from the pretrained state -----------------
        dec.load_state_dict(pre_state[0]); heads[tgt].load_state_dict(pre_state[1])
        ft_params = list(dec.parameters()) + [p for p in heads[tgt].parameters() if p.requires_grad]
        _fit([tgt_model], [Ftr], [Ytr], tgt_model, Fva, Yva, Ymt, Ysdt,
             ft_params, ft_epochs, lr=ft_lr)
        ft_preds.append(_predict(tgt_model, Fte, Ymt, Ysdt))
        if verbose:
            print(f"    [{kind} {tgt} seed {sd}] pretrain val={bv:.3f} ({time.time()-t0:.0f}s)", flush=True)
        del dec, heads, don_models, tgt_model
        if DEV.type == 'cuda': torch.cuda.empty_cache()

    return (mcorr(Yte.T, np.mean(zs_preds, axis=0)),
            mcorr(Yte.T, np.mean(ft_preds, axis=0)))
