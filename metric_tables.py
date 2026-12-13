"""Inline metric tables shared by the pion notebooks."""

from io import BytesIO

from IPython.display import Image, display
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def show_metric_tables(wd, jsd):
    """Display one PNG per metric, grouped by incident energy."""
    _show(wd, "WD/σ_G4", "×10⁻²", ("#ffe599", "#ffd966", "#bf9000"))
    _show(jsd, "JSD", "×10⁻⁴", ("#c9daf8", "#a4c2f4", "#6fa8dc"))


def _show(tables, metric, units, palette):
    rows = [[units, f"L2I {metric}", "L2I uncertainty", f"Atten {metric}",
             "Atten uncertainty", "Geant4 floor", "Floor uncertainty"]]
    colors = ["white"]
    for energy, color in zip((20, 50, 80), palette):
        rows.append([f"{energy} GeV"] + [""] * 6)
        colors.append("white")
        for label, *values in tables[energy].itertuples(name=None):
            rows.append([label] + [f"{value:.3f}" for value in values])
            colors.append(color)

    fig = Figure(figsize=(12, 0.29 * len(rows) + 0.08), dpi=200, facecolor="white")
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.003, 0.01, 0.994, 0.98])
    ax.set_axis_off()
    grid = ax.table(cellText=rows, cellLoc="center", bbox=[0, 0, 1, 1],
                    colWidths=[.20, .13, .13, .15, .14, .11, .14])
    grid.auto_set_font_size(False)
    grid.set_fontsize(9)
    for (i, j), cell in grid.get_celld().items():
        cell.set_facecolor(colors[i])
        cell.set_edgecolor("black")
        cell.set_linewidth(0.55)
        cell.set_text_props(color="black", family="DejaVu Sans",
                            weight="bold" if i == 0 or j == 0 else "normal")
    with BytesIO() as buffer:
        canvas.print_png(buffer)
        display(Image(data=buffer.getvalue(), width=1152))
