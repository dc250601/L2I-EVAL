import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.stats import wasserstein_distance
from dataclasses import replace
import showerdata


def plot_cog(
    geant4,
    l2i,
    attention,
    energy_label="10 GeV",
    dpi=300,
    n_bins=40,
    ratio_limits=(0.5, 1.5),
    axis="x",
):
    
    samples = {
        "Geant4": np.asarray(geant4, dtype=float).ravel(),
        "L2I": np.asarray(l2i, dtype=float).ravel(),
        "Attention": np.asarray(attention, dtype=float).ravel(),
    }
    _validate_cog(samples)
    if axis not in ("x", "y", "z"):
        raise ValueError("axis must be x, y or z.")
    xlabel = f"Centre of energy {axis} [layer]" if axis == "y" else f"Centre of energy {axis} [mm]"
    if not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer.")
    colors = {
        "L2I": "#0072B2",
        "Attention": "#E69F00",
    }

    for name, values in samples.items():
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError(f"{name}: empty sample or non-finite COG values.")

    lower, upper = ratio_limits
    if not lower < 1 < upper:
        raise ValueError("ratio_limits must bracket 1.")

    pooled = np.concatenate(list(samples.values()))

    left, right = pooled.min(), pooled.max()
    if left == right:
        left, right = left - 0.5, right + 0.5
    bins = np.linspace(left, right, n_bins + 1)
    centres = 0.5 * (bins[:-1] + bins[1:])

    counts, count_errors = {}, {}
    for name, values in samples.items():
        raw_counts = np.histogram(values, bins=bins)[0]
        scale = len(samples["Geant4"]) / len(values)
        counts[name] = raw_counts.astype(float) * scale
        count_errors[name] = np.sqrt(raw_counts) * scale

    reference = counts["Geant4"]
    reference_error = count_errors["Geant4"]
    valid = reference > 0

    lo, hi = np.quantile(pooled, [0.001, 0.999])
    if hi <= lo:
        lo, hi = bins[0], bins[-1]
    margin = 0.05 * (hi - lo)
    x_limits = (
        max(bins[0], lo - margin),
        min(bins[-1], hi + margin),
    )
    visible = (centres >= x_limits[0]) & (centres <= x_limits[1])

    with plt.rc_context({
        "font.family": "sans-serif",
        "font.size": 12,
        "axes.labelsize": 15,
        "legend.fontsize": 12,
        "axes.linewidth": 0.9,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }):
        fig, (ax, rx) = plt.subplots(
            2, 1,
            figsize=(6.2, 5.7),
            dpi=dpi,
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12},
        )

        ax.stairs(
            reference, bins,
            fill=True, color="0.65", alpha=0.8, linewidth=0.8,
        )
        ax.errorbar(
            centres[valid], reference[valid],
            yerr=reference_error[valid],
            fmt="none", ecolor="0.35",
            elinewidth=0.8, capsize=0,
        )

        ref_relative_error = np.divide(
            reference_error, reference,
            out=np.full_like(reference, np.nan),
            where=valid,
        )
        rx.stairs(
            1 + ref_relative_error,
            bins,
            baseline=1 - ref_relative_error,
            fill=True, color="0.6", alpha=0.25, linewidth=0,
        )
        rx.axhline(1, color="0.4", linewidth=1, zorder=1)

        for name, color in colors.items():
            values = counts[name]
            errors = count_errors[name]

            ax.stairs(
                values, bins, baseline=None,
                color=color, linewidth=1.6,
            )
            ax.errorbar(
                centres, values, yerr=errors,
                fmt="none", ecolor=color,
                elinewidth=0.7, capsize=0, alpha=0.8,
            )

            ratio = np.divide(
                values, reference,
                out=np.full_like(reference, np.nan),
                where=valid,
            )

            ratio_error = np.divide(
                errors, reference,
                out=np.full_like(errors, np.nan),
                where=valid,
            )

            inside = valid & (ratio >= lower) & (ratio <= upper)
            above = valid & (ratio > upper) & visible
            below = valid & (ratio < lower) & visible

            rx.stairs(
                np.where(inside, ratio, np.nan),
                bins, baseline=None,
                color=color, linewidth=1.4,
            )
            rx.errorbar(
                centres[inside], ratio[inside],
                yerr=ratio_error[inside],
                fmt="none", ecolor=color,
                elinewidth=0.8, capsize=0,
            )

            for selection, boundary, marker in [
                (above, upper, "^"),
                (below, lower, "v"),
            ]:
                rx.plot(
                    centres[selection],
                    np.full(selection.sum(), boundary),
                    linestyle="none",
                    marker=marker,
                    markersize=5,
                    markerfacecolor=color,
                    markeredgecolor="white",
                    markeredgewidth=0.4,
                    clip_on=False,
                    zorder=10,
                )

        ax.set_ylabel("# showers")
        rx.set_ylabel(f"{energy_label}\nratio", fontsize=12)
        rx.set_xlabel(xlabel)

        ax.set_ylim(
            0,
            1.12 * max(
                (counts[name] + count_errors[name]).max()
                for name in samples
            ),
        )
        rx.set_ylim(*ratio_limits)
        rx.set_yticks([lower, 1, upper])
        rx.set_xlim(*x_limits)
        ax.tick_params(labelbottom=False)

        handles = [
            Patch(
                facecolor="0.65", edgecolor="0.65",
                alpha=0.8, label="Geant4",
            ),
            *[
                Line2D([0], [0], color=color, linewidth=2, label=name)
                for name, color in colors.items()
            ],
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.99),
            ncol=3, frameon=False,
            handlelength=2.2, columnspacing=1.5,
        )

        fig.subplots_adjust(left=0.16, right=0.97, bottom=0.13, top=0.84)
        fig.align_ylabels([ax, rx])

        plt.show()

    return fig, (ax, rx)



def _validate_cog(samples):
    for name, values in samples.items():
        if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
            raise ValueError(f"{name}: expected a nonempty finite vector of COG values.")


def _cog_table(geant4, l2i, attention, axis, metric, n_bins, n_splits, seed):
    if axis not in ("x", "y", "z"):
        raise ValueError("axis must be x, y or z.")
    samples = {
        "Geant4": np.asarray(geant4, dtype=float),
        "L2I": np.asarray(l2i, dtype=float),
        "Attention": np.asarray(attention, dtype=float),
    }
    _validate_cog(samples)
    if not isinstance(n_splits, (int, np.integer)) or n_splits < 2:
        raise ValueError("n_splits must be an integer >= 2.")
    if any(len(values) < n_splits for values in samples.values()):
        raise ValueError("Insufficient showers for the requested subsets.")
    reference = samples["Geant4"]
    if metric == "JSD":
        if not isinstance(n_bins, (int, np.integer)) or n_bins < 2:
            raise ValueError("n_bins must be an integer >= 2.")
        edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 2:
            raise ValueError("Constant Geant4 COG values: quantile bins are degenerate.")
        edges[0], edges[-1] = -np.inf, np.inf
        scale, units = 1e4, "1e-4"
    else:
        reference_std = reference.std(ddof=0)
        if reference_std <= 0:
            raise ValueError("Constant Geant4 COG values: normalized WD is undefined.")
        scale, units = 1e2, "1e-2"

    def distance(a, b):
        if metric != "JSD":
            return wasserstein_distance(a, b) / reference_std
        p = np.histogram(a, bins=edges)[0].astype(float)
        q = np.histogram(b, bins=edges)[0].astype(float)
        p /= p.sum()
        q /= q.sum()
        mixture = 0.5 * (p + q)
        mp, mq = p > 0, q > 0
        return 0.5 * (
            np.sum(p[mp] * np.log(p[mp] / mixture[mp]))
            + np.sum(q[mq] * np.log(q[mq] / mixture[mq]))
        )

    row = {"Observable": f"Centre of gravity {axis}"}
    for name in ("L2I", "Attention"):
        rng = np.random.default_rng(seed)
        ref_parts = np.array_split(rng.permutation(len(reference)), n_splits)
        gen_parts = np.array_split(rng.permutation(len(samples[name])), n_splits)
        values = np.array([
            distance(reference[i], samples[name][j])
            for i, j in zip(ref_parts, gen_parts)
        ])
        row[f"{name} {metric}"] = values.mean() * scale
        row[f"{name} uncertainty"] = values.std(ddof=0) * scale

    rng = np.random.default_rng(seed)
    subset_size = len(reference) // n_splits
    floor = []
    for _ in range(n_splits):
        indices = rng.permutation(len(reference))
        floor.append(distance(
            reference[indices[:subset_size]],
            reference[indices[subset_size:2 * subset_size]],
        ))
    row["Geant4 floor"] = np.mean(floor) * scale
    row["Floor uncertainty"] = np.std(floor, ddof=0) * scale
    table = pd.DataFrame([row]).set_index("Observable")
    table.attrs["units"] = units
    return table


def cog_jsd_table(geant4, l2i, attention, axis="x", n_bins=25, n_splits=5, seed=0):
    return _cog_table(geant4, l2i, attention, axis, "JSD", n_bins, n_splits, seed)


def cog_wd_table(geant4, l2i, attention, axis="x", n_splits=5, seed=0):
    return _cog_table(geant4, l2i, attention, axis, "WD/σ_G4", 25, n_splits, seed)


def get_center_of_energy(showers, batch_size=1024, random_shift=True):
    if len(showers) == 0:
        raise ValueError("The shower sample is empty.")
    if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    geometry = replace(
        showerdata.detector.get_ILD_geometry(),
        ecal_threshold=0.01,
        hcal_threshold=0.01,
    )
    results = []
    for start in range(0, len(showers), batch_size):
        clustered = showerdata.cluster_module.cluster(
            showers[start:start + batch_size],
            random_shift=random_shift,
            detector_config=geometry,
        )
        mask = showerdata.observables.compute_threshold_mask(clustered, geometry)
        energy = np.sum(clustered.points[..., 3] * mask, axis=1)
        if np.any(energy <= 0):
            raise ValueError("A shower has no energy above the cut; its COG is undefined.")
        cog = showerdata.observables.calc_center_of_energy(
            clustered,
            detector_config=geometry,
        ).astype(np.float64)
        if not np.isfinite(cog).all():
            raise ValueError("Non-finite centre of energy.")
        results.append(np.column_stack((-cog[:, 1], cog[:, 2] + 0.5, cog[:, 0])))
    return np.concatenate(results, axis=0)
