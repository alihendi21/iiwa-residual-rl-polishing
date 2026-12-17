"""Episode metrics and summary statistics (mean with 95% confidence interval)."""
from __future__ import annotations

import numpy as np

from .task import Phase

SIM_DT = 1e-3
CONTACT_LOSS_N = 0.5   # N, below this the tool counts as lifted off
PAD_WIDTH = 0.010      # m, width of the polishing contact patch along the path (removal model)
LEAD = 0.03            # m, lead-in/lead-out at both path ends excluded from the removal metrics
REMOVAL_BAND = 0.2     # removal within +/-20 % of nominal counts as "evenly polished"
# foam pad (2D removal map)
PAD_LEAD = 0.05        # m, excluded at both path ends (pad radius + 1 cm: dwell at start/end)
PAD_BAND = 0.03        # m, polished strip used for the metrics: |u| <= 30 mm of the 80 mm pad
PAD_SIDE = (0.015, 0.03)  # m, the two side bands compared for the left/right imbalance
BURR_EXCLUDE = 0.005   # m, the burr ridge itself (+/-5 mm) is left out of the evenness metrics:
                       # extra removal there is the point of deburring; the dip around it counts


def episode_metrics(L: dict, force_ref: float, band: float = 0.2,
                    sweep_speed: float | None = None) -> dict:
    """Metrics of one episode from ``PolishingTask.log_arrays()``.

    All force metrics use the ground-truth contact force from the simulator,
    not the noisy sensor signal the controller sees.
    """
    ph = L["phase"]
    f = L["f_true"]
    sw = ph == Phase.SWEEP
    completed = bool(sw.any() and ph[-1] == Phase.DONE)
    out = {"completed": completed}
    if not sw.any():
        return out
    e = f[sw] - L["f_ref"][sw]
    out.update(
        force_rmse=float(np.sqrt(np.mean(e ** 2))),
        force_mae=float(np.mean(np.abs(e))),
        in_band=float(np.mean(np.abs(e) <= band * force_ref)),      # share of sweep within +/-20 %
        sweep_peak=float(f[sw].max()),
        # everything before the sweep: the impact can peak before contact is detected
        impact_peak=float(f[ph < Phase.SWEEP].max()),
        impact_overshoot=float(f[ph < Phase.SWEEP].max() / force_ref - 1.0),
        contact_loss_ms=float(np.sum(f[sw] < CONTACT_LOSS_N) * SIM_DT * 1e3),
        lateral_err_max_mm=float(np.abs(L["lateral_err"][sw]).max() * 1e3),
        tau_rms=float(np.sqrt(np.mean(L["tau"][sw] ** 2))),
        approach_time=float(L["t"][np.argmax(ph >= Phase.CONTACT)]),   # s until first contact
        cycle_time=float(L["t"][-1]),
    )
    if "removal_map" in L:
        out.update(pad_removal_metrics(L))
        cop = L["cop"][sw]
        out.update(cop_offset_mm=float(np.mean(np.hypot(cop[:, 0], cop[:, 1]))) * 1e3)
    elif sweep_speed is not None and "arc_true" in L:
        out.update(removal_metrics(L, force_ref, sweep_speed))
    return out


def pad_removal_region(L: dict):
    """Removal map of the foam pad restricted to the evaluated region.
    Returns (s [m], u [m], depth (len(s), len(u)))."""
    s, u, D = L["removal_s"], L["removal_u"], L["removal_map"]
    s0, s1 = L["removal_s_range"]
    rows = (s >= s0 + PAD_LEAD) & (s <= s1 - PAD_LEAD)
    cols = np.abs(u) <= PAD_BAND + 1e-9
    return s[rows], u[cols], D[np.ix_(rows, cols)]


def pad_removal_metrics(L: dict) -> dict:
    """Quality of the polished strip from the 2D removal map (1.0 = nominal removal).

    removal_cv:   unevenness along the path (std/mean of the across-strip average)
    removal_asym: left/right imbalance across the strip, |right - left| / mean (a tilted pad)
    removal_out_of_band, removal_min, removal_max: of the along-path profile, as for the ball
    burr_removal: mean removal on the burr ridge (only parts with a burr; higher = burr ground
                  down faster). The ridge is left out of the other metrics.
    """
    s, u, D = pad_removal_region(L)
    if D.size == 0:
        return {}
    out = {}
    burr_s = float(L.get("removal_burr_s", np.nan))
    if np.isfinite(burr_s):
        on_burr = np.abs(s - burr_s) <= BURR_EXCLUDE
        out["burr_removal"] = float(D[on_burr].mean()) if on_burr.any() else float("nan")
        D = D[~on_burr]
    prof = D.mean(axis=1)
    right = D[:, (u >= PAD_SIDE[0]) & (u <= PAD_SIDE[1] + 1e-9)].mean()
    left = D[:, (u <= -PAD_SIDE[0]) & (u >= -PAD_SIDE[1] - 1e-9)].mean()
    return dict(
        out,
        removal_cv=float(prof.std() / prof.mean()),
        removal_asym=float(abs(right - left) / D.mean()),
        removal_out_of_band=float(np.mean(np.abs(prof - 1.0) > REMOVAL_BAND)),
        removal_min=float(prof.min()),
        removal_max=float(prof.max()),
    )


def removal_profile(L: dict, force_ref: float, sweep_speed: float, bin_size: float = 0.001):
    """Material removal along the path (Preston's law) from the logged contact force.

    Preston: removal rate dh/dt = k_p * p * v_rel. With a rotating polishing pad, the relative
    speed v_rel is set by the spindle and is constant, and the pressure is p = F / A. So the
    depth removed at a point of the path is proportional to the integral of the contact force
    over the time the pad (width PAD_WIDTH) is over that point. The result is normalized by the
    removal of an ideal pass (force_ref at sweep_speed), so 1.0 = nominal, 0 = not polished.
    Returns (bin centres [m along the path], normalized removal).
    """
    ph, f, arc = L["phase"], L["f_true"], L["arc_true"]
    sw = ph == Phase.SWEEP
    if not sw.any():
        return np.array([]), np.array([])
    lo, hi = arc[sw].min(), arc[sw].max()
    edges = np.arange(lo, hi + bin_size, bin_size)
    n = len(edges)
    diff = np.zeros(n + 1)
    use = (ph == Phase.CONTACT) | sw
    a, w = arc[use], f[use] * SIM_DT
    i0 = np.clip(np.searchsorted(edges, a - PAD_WIDTH / 2), 0, n)
    i1 = np.clip(np.searchsorted(edges, a + PAD_WIDTH / 2), 0, n)
    np.add.at(diff, i0, w)
    np.add.at(diff, i1, -w)
    removal = np.cumsum(diff)[:n]
    nominal = force_ref * PAD_WIDTH / sweep_speed
    return edges, removal / nominal


def removal_metrics(L: dict, force_ref: float, sweep_speed: float) -> dict:
    x, h = removal_profile(L, force_ref, sweep_speed)
    if len(x) == 0:
        return {}
    inner = (x > x[0] + LEAD) & (x < x[-1] - LEAD)
    h = h[inner]
    return dict(
        removal_cv=float(h.std() / h.mean()),                       # unevenness (0 = perfectly even)
        removal_out_of_band=float(np.mean(np.abs(h - 1.0) > REMOVAL_BAND)),  # share of the path
        removal_min=float(h.min()),                                  # least polished spot
        removal_max=float(h.max()),                                  # most polished spot
    )


def summarize(rows: list[dict], keys: list[str] | None = None) -> dict:
    """Mean and 95% CI half-width (normal approximation) per metric."""
    keys = keys or [k for k in rows[0] if k != "completed" and isinstance(rows[0][k], float)]
    out = {}
    for k in keys:
        x = np.array([r[k] for r in rows if k in r and np.isfinite(r[k])])
        if len(x) == 0:
            continue
        ci = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
        out[k] = (float(x.mean()), float(ci), len(x))
    out["completed"] = (float(np.mean([r["completed"] for r in rows])), float("nan"), len(rows))
    return out


HIGHER_IS_BETTER = {"in_band", "removal_min", "burr_removal", "completed"}


def paired_comparison(rows: list[dict], ref_rows: list[dict], keys: list[str],
                      n_boot: int = 4000, seed: int = 0) -> dict:
    """Paired difference (rows - ref_rows) on the same test parts (matched by seed).

    Returns per metric: (mean difference, 95 % bootstrap CI low, high, share of parts on which
    `rows` is better). Pairing removes the part-to-part variation, so small but consistent
    differences become visible that unpaired confidence intervals would hide.
    """
    ref = {r["seed"]: r for r in ref_rows}
    rng = np.random.default_rng(seed)
    out = {}
    for k in keys:
        d = np.array([r[k] - ref[r["seed"]][k] for r in rows
                      if r["seed"] in ref and k in r and k in ref[r["seed"]]
                      and np.isfinite(r[k]) and np.isfinite(ref[r["seed"]][k])])
        if len(d) == 0:
            continue
        boot = rng.choice(d, size=(n_boot, len(d))).mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        better = np.mean(d > 0) if k in HIGHER_IS_BETTER else np.mean(d < 0)
        out[k] = (float(d.mean()), float(lo), float(hi), float(better))
    return out


def format_paired(paired: dict, name: str, ref: str) -> str:
    lines = [f"| metric | {name} − {ref} (mean) | 95 % CI | {name} better on |",
             "|---|---|---|---|"]
    for k, (m, lo, hi, b) in paired.items():
        lines.append(f"| {k} | {m:+.4g} | [{lo:+.3g}, {hi:+.3g}] | {100 * b:.0f} % of parts |")
    return "\n".join(lines)


def format_table(summaries: dict[str, dict]) -> str:
    """Markdown table: one column per controller."""
    names = list(summaries)
    keys = [k for k in summaries[names[0]]]
    lines = ["| metric | " + " | ".join(names) + " |",
             "|---|" + "---|" * len(names)]
    for k in keys:
        cells = []
        for n in names:
            m, ci, _ = summaries[n].get(k, (float("nan"),) * 3)
            cells.append(f"{m:.3g}" if not np.isfinite(ci) else f"{m:.3g} ± {ci:.2g}")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
