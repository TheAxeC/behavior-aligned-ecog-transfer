"""
Computational cost of the decoder (reviewer 1, point 6): parameter count, multiply-accumulate and
FLOP counts, single-window inference latency on GPU and CPU, and peak GPU memory. Reported for the
proposed model and for the same-protocol baselines, so the deployment claim against foundation-model
decoders rests on measured numbers rather than on the calibration time alone.

Three things are measured separately, because a clinic pays all three:
  align    the behaviour-supervised projection, a single (channels x D) matrix multiply per frame;
  features the filterbank + Hilbert envelope front end, timed as wall-clock on one subject's record;
  decoder  the TCN itself.
FLOPs are counted analytically from the shapes each layer actually sees during a forward pass
(hooks), so padding and dilation are accounted for. We report MACs and FLOPs = 2 x MACs.

Run: python3 -m experiments.run_complexity   (from ~/projects/ward/code)
"""
import os, csv, time
import numpy as np
import torch
import torch.nn as nn

from core.run_xsubject_hd import load, spatial_filters, SUBJECTS, norm
from core.seq_decoder import aligned_seq, build_model, DILATIONS
from core.bttn_finger import set_preset, DEV
import core.run_xsubject_hd as H

PRESET, R, WIDTH = 'full', 4, 128
PROBE = 'zt'                  # one subject's record for the front-end timing
WIN_S = 1.0                   # latency is quoted per second of signal
RESULTS = os.environ.get("WARD_RESULTS",
                        os.path.join(os.path.dirname(__file__), "..", "results"))


def count_macs(model, x):
    """MACs for one forward pass at this input shape, from the shapes the layers actually see."""
    macs = {'n': 0}
    hooks = []

    def conv_hook(m, inp, out):
        # out: (B, C_out, L_out); each output element costs C_in/groups * kernel MACs
        macs['n'] += out.numel() * (m.in_channels // m.groups) * m.kernel_size[0]

    def lin_hook(m, inp, out):
        macs['n'] += out.numel() * m.in_features

    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))
    model.eval()
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return int(macs['n'])


def latency(model, x, n_warm=10, n_rep=50):
    """median forward-pass latency in milliseconds at this input shape, on x's device."""
    model.eval()
    cuda = x.device.type == 'cuda'
    with torch.no_grad():
        for _ in range(n_warm):
            model(x)
        if cuda:
            torch.cuda.synchronize()
        ts = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            model(x)
            if cuda:
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts)), float(np.percentile(ts, 95))


def peak_mem_mb(model, x):
    """peak GPU memory for one forward pass, in MiB (nan off CUDA)."""
    if x.device.type != 'cuda':
        return float('nan')
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model.eval()
    with torch.no_grad():
        model(x)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024 ** 2)


def frontend_seconds(c, Wf):
    """wall-clock of the deployed front end on one subject: filterbank + Hilbert, then the
    alignment projection. Reported per second of recorded signal."""
    x, y = load(c)
    secs = len(x) / H.FS
    t0 = time.perf_counter()
    F = H.spec(norm(x))                                   # (T, ch, bands)
    t_spec = time.perf_counter() - t0
    t0 = time.perf_counter()
    np.einsum('ck,tcf->tkf', Wf, F, optimize=True)
    t_align = time.perf_counter() - t0
    return t_spec / secs, t_align / secs, F.shape


def main():
    set_preset(PRESET)
    n_frames = int(WIN_S * H.DS)
    print(f"# ward complexity [{PRESET} R={R} width={WIDTH}] dev={DEV}  window={WIN_S}s = {n_frames} frames",
          flush=True)

    x, y = load(PROBE); te = int(0.8 * len(x))
    Wf = spatial_filters(x[:te], y[:te], R)
    n_ch, D = Wf.shape
    t_spec, t_align, Fshape = frontend_seconds(PROBE, Wf)
    n_bands = Fshape[2]
    print(f"# subject {PROBE}: {n_ch} channels -> D={D} components, {n_bands} bands", flush=True)
    print(f"# front end per second of signal: filterbank+Hilbert {t_spec*1e3:.2f} ms, "
          f"alignment {t_align*1e3:.3f} ms", flush=True)

    # channel counts the two input spaces present to the decoder
    c_in_ours = D * n_bands
    c_in_first43 = 43 * n_bands
    models = [
        ("ours (behaviour-aligned + TCN)", c_in_ours),
        ("first-43 channels + TCN", c_in_first43),
        ("first-43 + Euclidean Alignment + TCN", c_in_first43),
    ]

    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, "ward_complexity.csv"); rows = []
    for name, c_in in models:
        m = build_model(c_in, width=WIDTH, dilations=DILATIONS)
        npar = int(sum(p.numel() for p in m.parameters()))
        xc = torch.zeros(1, c_in, n_frames)
        macs = count_macs(m, xc)
        cpu_ms, cpu_p95 = latency(m, xc)
        if DEV.type == 'cuda':
            mg = m.to(DEV); xg = xc.to(DEV)
            gpu_ms, gpu_p95 = latency(mg, xg)
            mem = peak_mem_mb(mg, xg)
            mg.to('cpu')
        else:
            gpu_ms = gpu_p95 = mem = float('nan')
        # the alignment matmul, per window: T x channels x D x bands MACs
        align_macs = n_frames * n_ch * D * n_bands if name.startswith("ours") else 0
        rows.append(dict(model=name, c_in=c_in, params=npar,
                         decoder_macs_per_s=macs, decoder_gflops_per_s=round(2 * macs / 1e9, 3),
                         align_macs_per_s=align_macs,
                         gpu_ms=round(gpu_ms, 3), gpu_ms_p95=round(gpu_p95, 3),
                         cpu_ms=round(cpu_ms, 3), cpu_ms_p95=round(cpu_p95, 3),
                         peak_gpu_mib=round(mem, 1),
                         frontend_ms_per_s=round(t_spec * 1e3, 2),
                         align_ms_per_s=round(t_align * 1e3, 3)))
        print(f"  {name}: params={npar:,}  {2*macs/1e9:.3f} GFLOP/s-of-signal  "
              f"gpu={gpu_ms:.2f}ms cpu={cpu_ms:.2f}ms peak={mem:.1f}MiB", flush=True)

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"# -> {out}", flush=True)
    print("# NOTE latency is one forward pass over a 1 s window; the decoder is length-preserving "
          "and causal-padded, so this is the streaming cost per second of signal.", flush=True)


if __name__ == "__main__":
    main()
