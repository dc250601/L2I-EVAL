import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import showerdata
import os
import numpy as np
import LazyEval
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


def plot_energy_sum(
    geant4,
    l2i,
    attention,
    energy_label="10 GeV",
    dpi=300,
    n_bins=40,
    ratio_limits=(0.5, 1.5),
    xlabel="Visible energy [MeV]",
):
    """Plot per-shower energy sums in MeV, with counting errors and ratios."""
    samples = {
        "Geant4": np.asarray(geant4, dtype=float).ravel(),
        "L2I": np.asarray(l2i, dtype=float).ravel(),
        "Attention": np.asarray(attention, dtype=float).ravel(),
    }
    colors = {
        "L2I": "#0072B2",
        "Attention": "#E69F00",
    }

    for name, values in samples.items():
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError(f"{name}: empty sample or non-finite energies.")

    lower, upper = ratio_limits
    if not lower < 1 < upper:
        raise ValueError("ratio_limits must bracket 1.")

    pooled = np.concatenate(list(samples.values()))
    if pooled.min() == pooled.max():
        raise ValueError("All energies are identical; cannot define the plot range.")

    bins = np.linspace(pooled.min(), pooled.max(), n_bins + 1)
    centres = 0.5 * (bins[:-1] + bins[1:])

    # Rescale all histograms to the Geant4 sample size.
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

        # Geant4 relative uncertainty around unity.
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

            # Model uncertainty only; Geant4 uncertainty is the grey band.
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



def plot_ecal_energy_sum(
    energy_per_layer_geant4,
    energy_per_layer_l2i,
    energy_per_layer_atten,
    energy_label="10 GeV",
    dpi=300,
    n_bins=40,
    ratio_limits=(0.5, 1.5),
):
    return plot_energy_sum(
        geant4=np.asarray(energy_per_layer_geant4)[:, :30].sum(
            axis=1, dtype=np.float64
        ),
        l2i=np.asarray(energy_per_layer_l2i)[:, :30].sum(
            axis=1, dtype=np.float64
        ),
        attention=np.asarray(energy_per_layer_atten)[:, :30].sum(
            axis=1, dtype=np.float64
        ),
        energy_label=energy_label,
        dpi=dpi,
        n_bins=n_bins,
        ratio_limits=ratio_limits,
        xlabel="ECal visible energy [MeV]",
    )

def plot_hcal_energy_sum(
    energy_per_layer_geant4,
    energy_per_layer_l2i,
    energy_per_layer_atten,
    energy_label="10 GeV",
    dpi=300,
    n_bins=40,
    ratio_limits=(0.5, 1.5),
):
    return plot_energy_sum(
        geant4=np.asarray(energy_per_layer_geant4)[:, 30:78].sum(
            axis=1, dtype=np.float64
        ),
        l2i=np.asarray(energy_per_layer_l2i)[:, 30:78].sum(
            axis=1, dtype=np.float64
        ),
        attention=np.asarray(energy_per_layer_atten)[:, 30:78].sum(
            axis=1, dtype=np.float64
        ),
        energy_label=energy_label,
        dpi=dpi,
        n_bins=n_bins,
        ratio_limits=ratio_limits,
        xlabel="HCal visible energy [MeV]",
    )





def energy_sum_jsd_table(
    energy_per_layer_geant4,
    energy_per_layer_l2i,
    energy_per_layer_atten,
    n_bins=25,
    n_splits=5,
    seed=0,
):
    """Return JSD means and subset standard deviations, in units of 10^-4."""
    datasets = {
        "Geant4": np.asarray(energy_per_layer_geant4, dtype=np.float64),
        "L2I": np.asarray(energy_per_layer_l2i, dtype=np.float64),
        "Attention": np.asarray(energy_per_layer_atten, dtype=np.float64),
    }

    if n_splits < 2 or n_bins < 2:
        raise ValueError("n_splits and n_bins must both be at least 2.")

    for name, data in datasets.items():
        if data.ndim != 2 or data.shape[1] != 78:
            raise ValueError(f"{name}: expected shape (n_showers, 78).")
        if len(data) < n_splits or not np.isfinite(data).all():
            raise ValueError(f"{name}: insufficient showers or non-finite data.")

    def jsd(a, b, edges):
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

    rows = []
    for observable, layers in [
        ("Total energy sum", slice(0, 78)),
        ("ECal energy sum", slice(0, 30)),
        ("HCal energy sum", slice(30, 78)),
    ]:
        sums = {
            name: data[:, layers].sum(axis=1)
            for name, data in datasets.items()
        }
        reference = sums["Geant4"]

        # Shared bins derived from the entire Geant4 sample.
        edges = np.unique(
            np.quantile(reference, np.linspace(0, 1, n_bins + 1))
        )
        if len(edges) < 2:
            raise ValueError(f"{observable}: constant Geant4 distribution.")
        edges[0], edges[-1] = -np.inf, np.inf

        row = {"Observable": observable}

        for name in ("L2I", "Attention"):
            # Restarting gives both models the same reference subsets.
            rng = np.random.default_rng(seed)
            ref_parts = np.array_split(
                rng.permutation(len(reference)), n_splits
            )
            gen_parts = np.array_split(
                rng.permutation(len(sums[name])), n_splits
            )

            values = np.array([
                jsd(reference[i], sums[name][j], edges)
                for i, j in zip(ref_parts, gen_parts)
            ])

            row[f"{name} JSD"] = values.mean() * 1e4
            row[f"{name} uncertainty"] = values.std(ddof=0) * 1e4

        # Each floor comparison uses two disjoint reference subsets.
        # Different comparisons may overlap.
        rng = np.random.default_rng(seed)
        subset_size = len(reference) // n_splits
        floor = []
        for _ in range(n_splits):
            indices = rng.permutation(len(reference))
            floor.append(jsd(
                reference[indices[:subset_size]],
                reference[indices[subset_size:2 * subset_size]],
                edges,
            ))

        row["Geant4 floor"] = np.mean(floor) * 1e4
        row["Floor uncertainty"] = np.std(floor, ddof=0) * 1e4
        rows.append(row)

    table = pd.DataFrame(rows).set_index("Observable")
    table.attrs["units"] = "1e-4"
    return table


def energy_sum_wd_table(
    energy_per_layer_geant4,
    energy_per_layer_l2i,
    energy_per_layer_atten,
    n_splits=5,
    seed=0,
):
    """Return normalized WD means and subset standard deviations, ×10^-2."""
    datasets = {
        "Geant4": np.asarray(energy_per_layer_geant4, dtype=np.float64),
        "L2I": np.asarray(energy_per_layer_l2i, dtype=np.float64),
        "Attention": np.asarray(energy_per_layer_atten, dtype=np.float64),
    }

    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    for name, data in datasets.items():
        if data.ndim != 2 or data.shape[1] != 78:
            raise ValueError(f"{name}: expected shape (n_showers, 78).")
        if len(data) < n_splits or not np.isfinite(data).all():
            raise ValueError(f"{name}: insufficient showers or non-finite data.")

    rows = []
    for observable, layers in [
        ("Total energy sum", slice(0, 78)),
        ("ECal energy sum", slice(0, 30)),
        ("HCal energy sum", slice(30, 78)),
    ]:
        sums = {
            name: data[:, layers].sum(axis=1)
            for name, data in datasets.items()
        }
        reference = sums["Geant4"]

        # One normalization from the complete reference sample.
        reference_std = reference.std(ddof=0)
        if reference_std <= 0:
            raise ValueError(f"{observable}: Geant4 standard deviation is zero.")

        row = {"Observable": observable}

        for name in ("L2I", "Attention"):
            # Same subset construction as energy_sum_jsd_table.
            rng = np.random.default_rng(seed)
            ref_parts = np.array_split(
                rng.permutation(len(reference)), n_splits
            )
            gen_parts = np.array_split(
                rng.permutation(len(sums[name])), n_splits
            )

            values = np.array([
                wasserstein_distance(reference[i], sums[name][j])
                / reference_std
                for i, j in zip(ref_parts, gen_parts)
            ])

            row[f"{name} WD/σ_G4"] = values.mean() * 1e2
            row[f"{name} uncertainty"] = values.std(ddof=0) * 1e2

        # Geant4 floor: disjoint subsets within each comparison.
        rng = np.random.default_rng(seed)
        subset_size = len(reference) // n_splits
        floor = []
        for _ in range(n_splits):
            indices = rng.permutation(len(reference))
            floor.append(
                wasserstein_distance(
                    reference[indices[:subset_size]],
                    reference[indices[subset_size:2 * subset_size]],
                ) / reference_std
            )

        row["Geant4 floor"] = np.mean(floor) * 1e2
        row["Floor uncertainty"] = np.std(floor, ddof=0) * 1e2
        rows.append(row)

    table = pd.DataFrame(rows).set_index("Observable")
    table.attrs["units"] = "1e-2"
    return table


