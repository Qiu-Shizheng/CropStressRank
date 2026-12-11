from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7, "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False})


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(path.with_suffix(".pdf"), facecolor="white")
    fig.savefig(path.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def architecture(output):
    fig, ax = plt.subplots(figsize=(7.2, 7.2))
    fig.subplots_adjust(left=.025, right=.975, bottom=.025, top=.975)
    ax.set(xlim=(0, 10), ylim=(0, 10))
    ax.axis("off")
    boxes = []
    def box(x, y, w, h, label, color):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.06", linewidth=.8, edgecolor="#53626b", facecolor=color)
        ax.add_patch(patch)
        text = ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", linespacing=1.5)
        boxes.append((patch, text))
    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, linewidth=.9, color="#53626b"))
    ax.text(.2, 9.7, "PhytoAdaptFM", fontsize=13, weight="bold")
    box(.5, 8.55, 3.8, .65, "Regulatory DNA sequence", "#dbeaf0")
    box(5.7, 8.55, 3.8, .65, "Amino-acid sequence", "#e6eddf")
    box(.5, 7.15, 3.8, .85, "Multiscale DNA encoder\nAnchor-relative sequence memory", "#dbeaf0")
    box(5.7, 7.15, 3.8, .85, "Multiscale protein encoder\nResidue-position sequence memory", "#e6eddf")
    arrow((2.4, 8.5), (2.4, 8.05))
    arrow((7.6, 8.5), (7.6, 8.05))
    box(2.1, 5.65, 5.8, .9, "Shared latent programs\nModality routing and interaction", "#e9e6ee")
    arrow((2.4, 7.1), (3.5, 6.6))
    arrow((7.6, 7.1), (6.5, 6.6))
    box(.35, 3.95, 3.5, .9, "Condition-independent branch\nFunctional and stress-type scores", "#e9e6ee")
    box(5.3, 3.95, 4.35, .9, "Condition-guided readback\nLocal sequence memory", "#f1e5de")
    arrow((3.4, 5.6), (2.1, 4.9))
    arrow((6.6, 5.6), (7.4, 4.9))
    ax.text(8.65, 5.25, "Control / treatment", ha="center", fontsize=7.5)
    arrow((8.65, 5.1), (8.65, 4.9))
    box(5.3, 2.3, 4.35, .9, "Shared state function\nTreatment minus control", "#f1e5de")
    arrow((7.4, 3.9), (7.4, 3.25))
    box(.35, .55, 3.5, .95, "Sequence reconstruction\nNucleotide and residue masking", "#eef0f2")
    box(5.3, .55, 4.35, .95, "Regulatory change\nAllele / intervention interactions", "#f1e5de")
    ax.plot([4.35, 4.35], [5.6, 1.03], color="#53626b", lw=.9)
    arrow((4.35, 1.03), (3.9, 1.03))
    arrow((7.4, 2.25), (7.4, 1.55))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for patch, text in boxes:
        outer, inner = patch.get_window_extent(renderer), text.get_window_extent(renderer)
        if inner.x0 < outer.x0 or inner.x1 > outer.x1 or inner.y0 < outer.y0 or inner.y1 > outer.y1:
            raise ValueError(f"Diagram text exceeds its box: {text.get_text()}")
    save(fig, output / "architecture")


def curves(run, output):
    rows = list(csv.DictReader((run / "history.csv").open()))
    epochs = [int(row["epoch"]) for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    fig.subplots_adjust(left=.1, right=.98, bottom=.18, top=.8, wspace=.38)
    for ax, task, letter, title in zip(axes, ("dna", "protein"), ("a", "b"), ("Nucleotide reconstruction", "Residue reconstruction")):
        for key, label, color, style in ((f"train_{task}_ce", "Training", "#547c9b", "-"), (f"val_{task}_ce", "Validation", "#b56b65", "-"), (f"val_{task}_unigram_ce", "Unigram baseline", "#757575", "--")):
            ax.plot(epochs, [float(row[key]) for row in rows], label=label, color=color, ls=style, marker="o" if style == "-" else None, ms=3, lw=1.3)
        ax.set(xlabel="Epoch", ylabel="Cross-entropy (nats)", title=title, xticks=epochs)
        ax.text(-.2, 1.1, letter, transform=ax.transAxes, weight="bold", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.53, .99), ncol=3, fontsize=8)
    save(fig, output / "pretraining_curves")
    with (output / "pretraining_source_data.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    architecture(args.output)
    if args.run:
        if not (args.run / "completed.json").exists():
            raise ValueError("Final training figure requires a completed run")
        curves(args.run, args.output)
    contract = {"architecture": {"claim": "Architectural information flow, not validated biological mechanisms", "archetype": "schematic", "dimensions_inches": [7.2, 7.2], "text_box_bounds_checked": True}, "pretraining": {"claim": "Observed sequence reconstruction learning relative to train-fitted unigram baselines", "archetype": "quantitative_grid", "independent_runs": 1, "confidence_intervals": "not_available_single_seed", "not_functional_performance": True}, "backend": "Python matplotlib", "exports": ["PNG300dpi", "PDF", "SVG_editable_text"]}
    (args.output / "figure_contract.json").write_text(json.dumps(contract, indent=2) + "\n")


if __name__ == "__main__":
    main()
