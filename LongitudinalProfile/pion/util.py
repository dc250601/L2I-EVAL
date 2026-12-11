import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
from dataclasses import replace
import showerdata


DETECTOR_CONFIG = replace(
    showerdata.detector.get_ILD_geometry(),
    ecal_threshold=0.01,
    hcal_threshold=0.01,
)


def _validate(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != 78 or len(values) < 2:
        raise ValueError("Expected at least two showers with 78 layer energies each.")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Layer energies must be finite and nonnegative.")
    if np.any(values.sum(axis=1) <= 0):
        raise ValueError("A shower has no energy above the threshold.")
    return values


def plot_longitudinal_profile(
    geant4, l2i, attention, energy_label="20 GeV", dpi=300,
    ratio_limits=(0.8, 1.2), energy_limits=(0.9, None),
):
    samples = {"Geant4": _validate(geant4), "L2I": _validate(l2i), "Attention": _validate(attention)}
    means = {name: values.mean(axis=0) for name, values in samples.items()}
    errors = {name: values.std(axis=0, ddof=1) / np.sqrt(len(values)) for name, values in samples.items()}
    layers = np.arange(78)
    bins = np.arange(79) - 0.5
    reference = means["Geant4"]
    valid = reference > 0
    lower, upper = ratio_limits
    if not lower < 1 < upper:
        raise ValueError("ratio_limits must bracket one.")
    ymin, ymax = energy_limits
    if ymin <= 0 or (ymax is not None and ymax <= ymin):
        raise ValueError("energy_limits must be positive and increasing.")
    if ymax is None:
        ymax = max(ymin * 10, 1.25 * max((means[n] + errors[n]).max() for n in samples))
    styles = {"L2I": ("#0072B2", "--", "o"), "Attention": ("#E69F00", "-.", "s")}
    with plt.rc_context({
        "font.family": "sans-serif", "font.size": 12, "axes.labelsize": 15,
        "legend.fontsize": 12, "axes.linewidth": 0.9,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
    }):
        fig, (ax, rx) = plt.subplots(
            2, 1, figsize=(6.2, 5.7), dpi=dpi, sharex=True,
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12},
        )
        ax.stairs(np.where(valid, reference, np.nan), bins, baseline=ymin, fill=True, color="0.65", alpha=0.3, linewidth=0, zorder=0)
        ax.stairs(np.where(valid, reference, np.nan), bins, baseline=None, color="black", linewidth=2)
        ax.errorbar(layers[valid], reference[valid], yerr=errors["Geant4"][valid], fmt="none", ecolor="0.35", elinewidth=0.8)
        rel = np.divide(errors["Geant4"], reference, out=np.full(78, np.nan), where=valid)
        rx.stairs(1 + rel, bins, baseline=1 - rel, fill=True, color="0.6", alpha=0.25, linewidth=0)
        rx.axhline(1, color="0.35", linestyle="--", linewidth=1)
        for name, (color, linestyle, marker) in styles.items():
            values, error = means[name], errors[name]
            ax.stairs(np.where(values > 0, values, np.nan), bins, baseline=ymin, fill=True, color=color, alpha=0.15, linewidth=0, zorder=0)
            ax.stairs(np.where(values > 0, values, np.nan), bins, baseline=None, color=color, linestyle=linestyle, linewidth=1.6)
            ax.errorbar(layers, values, yerr=error, fmt="none", ecolor=color, elinewidth=0.7)
            ax.plot(layers[::5], values[::5], linestyle="none", marker=marker, markersize=3, markerfacecolor="none", color=color)
            ratio = np.divide(values, reference, out=np.full(78, np.nan), where=valid)
            ratio_error = np.divide(error, reference, out=np.full(78, np.nan), where=valid)
            inside = valid & (ratio >= lower) & (ratio <= upper)
            rx.stairs(np.where(inside, ratio, np.nan), bins, baseline=None, color=color, linestyle=linestyle, linewidth=1.4)
            rx.stairs(np.where(inside, ratio + ratio_error, np.nan), bins, baseline=np.where(inside, ratio - ratio_error, np.nan), fill=True, color=color, alpha=0.15, linewidth=0)
            rx.errorbar(layers[inside], ratio[inside], yerr=ratio_error[inside], fmt="none", ecolor=color, elinewidth=0.7)
            for selection, boundary, marker in ((valid & (ratio > upper), upper, "^"), (valid & (ratio < lower), lower, "v")):
                rx.plot(layers[selection], np.full(selection.sum(), boundary), linestyle="none", marker=marker, markersize=5, color=color, markeredgecolor="white", markeredgewidth=0.4, clip_on=False, zorder=10)
        ax.set_yscale("log")
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel("Mean energy [MeV]")
        ax.text(0.03, 0.95, f"Pion\n{energy_label}", transform=ax.transAxes, va="top", fontsize=12)
        rx.set_xlim(-0.5, 80)
        rx.set_xticks(np.arange(0, 81, 10))
        rx.set_ylim(lower, upper)
        rx.set_yticks([0.9, 1, 1.1] if (lower, upper) == (0.8, 1.2) else [lower, 1, upper])
        rx.set_ylabel("Model / G4", fontsize=12)
        rx.set_xlabel("Layer")
        ax.grid(axis="y", which="major", alpha=0.2)
        rx.grid(axis="y", which="major", alpha=0.2)
        handles = [Line2D([0], [0], color="black", linewidth=2, label="Geant4")]
        handles += [Line2D([0], [0], color=c, linestyle=s, marker=m, markerfacecolor="none", markersize=4, label=n) for n, (c, s, m) in styles.items()]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False)
        fig.subplots_adjust(left=0.16, right=0.97, bottom=0.13, top=0.84)
        fig.align_ylabels([ax, rx])
        plt.show()
    return fig, (ax, rx)


def _profile_table(geant4, l2i, attention, metric, n_splits, seed):
    samples = {"Geant4": _validate(geant4), "L2I": _validate(l2i), "Attention": _validate(attention)}
    if not isinstance(n_splits, (int, np.integer)) or n_splits < 2:
        raise ValueError("n_splits must be an integer >= 2.")
    if any(len(v) < n_splits for v in samples.values()):
        raise ValueError("Insufficient showers for the requested subsets.")
    reference = samples["Geant4"]
    layers = np.arange(78, dtype=float)
    ref_weights = reference.sum(axis=0)
    ref_weights /= ref_weights.sum()
    ref_mean = np.dot(layers, ref_weights)
    ref_std = np.sqrt(np.dot((layers - ref_mean) ** 2, ref_weights))
    if metric != "JSD" and ref_std <= 0:
        raise ValueError("Normalized WD is undefined for a zero-width reference profile.")

    def distance(a, b):
        p, q = a.sum(axis=0), b.sum(axis=0)
        if metric == "JSD":
            return jensenshannon(p, q, base=np.e) ** 2
        return wasserstein_distance(layers, layers, u_weights=p, v_weights=q) / ref_std

    scale = 1e4 if metric == "JSD" else 1e2
    row = {"Observable": "Longitudinal profile"}
    for name in ("L2I", "Attention"):
        rng = np.random.default_rng(seed)
        ref_parts = np.array_split(rng.permutation(len(reference)), n_splits)
        gen_parts = np.array_split(rng.permutation(len(samples[name])), n_splits)
        values = np.array([distance(reference[i], samples[name][j]) for i, j in zip(ref_parts, gen_parts)])
        row[f"{name} {metric}"] = values.mean() * scale
        row[f"{name} uncertainty"] = values.std(ddof=0) * scale
    rng = np.random.default_rng(seed)
    subset_size = len(reference) // n_splits
    floor = []
    for _ in range(n_splits):
        indices = rng.permutation(len(reference))
        floor.append(distance(reference[indices[:subset_size]], reference[indices[subset_size:2 * subset_size]]))
    row["Geant4 floor"] = np.mean(floor) * scale
    row["Floor uncertainty"] = np.std(floor, ddof=0) * scale
    table = pd.DataFrame([row]).set_index("Observable")
    table.attrs["units"] = "1e-4" if metric == "JSD" else "1e-2"
    return table


def longitudinal_jsd_table(geant4, l2i, attention, n_splits=5, seed=0):
    return _profile_table(geant4, l2i, attention, "JSD", n_splits, seed)


def longitudinal_wd_table(geant4, l2i, attention, n_splits=5, seed=0):
    return _profile_table(geant4, l2i, attention, "WD/σ_G4", n_splits, seed)
