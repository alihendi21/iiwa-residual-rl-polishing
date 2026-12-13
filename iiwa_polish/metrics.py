"""Episode metrics and summary statistics (mean with 95% confidence interval)."""
from __future__ import annotations

import numpy as np

from .task import Phase

SIM_DT = 1e-3
CONTACT_LOSS_N = 0.5   # N, below this the tool counts as lifted off


def episode_metrics(L: dict, force_ref: float, band: float = 0.2) -> dict:
    """Metrics of one episode from ``PolishingTask.log_arrays()``.

    All force metrics use the ground-truth contact force from the simulator,
    not the noisy sensor signal the controller sees.
    """
    ph = L["phase"]
    f = L["f_true"]
    sw = ph == Phase.SWEEP
    ct = ph == Phase.CONTACT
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
        impact_peak=float(f[ct].max()) if ct.any() else float("nan"),
        impact_overshoot=float(f[ct].max() / force_ref - 1.0) if ct.any() else float("nan"),
        contact_loss_ms=float(np.sum(f[sw] < CONTACT_LOSS_N) * SIM_DT * 1e3),
        lateral_err_max_mm=float(np.abs(L["lateral_err"][sw]).max() * 1e3),
        tau_rms=float(np.sqrt(np.mean(L["tau"][sw] ** 2))),
        approach_time=float(L["t"][np.argmax(ph >= Phase.CONTACT)]),   # s until first contact
        cycle_time=float(L["t"][-1]),
    )
    return out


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
