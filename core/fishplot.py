import base64
import io
from pathlib import Path
import threading

import matplotlib
matplotlib.use("Agg")  # Non-GUI backend so FastAPI/Windows never crashes on background threads
import matplotlib.pyplot as plt
import pandas as pd
from pyfish import fish_plot, process_data, setup_figure

_PLOT_LOCK = threading.Lock()


def _sim_to_pyfish_tables(mode_data: dict, scale: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Convert a simulate_therapy() mode dict ('monotherapy' or 'rotation') into:
      - populations_df: columns ['Id', 'Step', 'Pop'] (positive/non-negative ints)
      - parent_tree_df: columns ['ParentId', 'ChildId'] (Trunk clone 0 -> Subclones 1..N)
    """
    trajectories: dict[str, list[float]] = mode_data["clone_trajectories"]
    steps: list[int] = mode_data["time_steps"]
    clone_names = list(trajectories.keys())

    pop_rows = []
    num_steps = len(steps)
    for t_idx, step in enumerate(steps):
        total_at_step = sum(trajectories[name][t_idx] for name in clone_names)
        # ID 0 (Trunk parent) must include its children so PyFish nests ID 1 inside it
        pop_rows.append([0, int(step), max(1, int(round(total_at_step * scale)))])
        for clone_id in range(1, len(clone_names)):
            val = trajectories[clone_names[clone_id]][t_idx]
            pop_rows.append([clone_id, int(step), max(0, int(round(val * scale)))])

    populations_df = pd.DataFrame(pop_rows, columns=["Id", "Step", "Pop"])

    # Trunk (Id=0) is the ancestral parent of all detected branch/resistant subclones
    tree_rows = [[0, cid] for cid in range(1, len(clone_names))]
    parent_tree_df = pd.DataFrame(tree_rows, columns=["ParentId", "ChildId"])

    return populations_df, parent_tree_df, clone_names


def render_fishplot_bytes(
    sim_result: dict,
    mode: str = "monotherapy",
    title: str | None = None,
) -> bytes:
    """Render a PyFish clonal evolution fishplot to PNG bytes."""
    if mode not in sim_result or "clone_trajectories" not in sim_result[mode]:
        raise ValueError(f"Mode '{mode}' not found in simulation result.")

    populations_df, parent_tree_df, clone_names = _sim_to_pyfish_tables(sim_result[mode])
    if parent_tree_df.empty:
        raise ValueError("PyFish requires at least 2 clones (parent and child) to plot.")

    with _PLOT_LOCK:
        plt.close("all")
        data = process_data(populations_df, parent_tree_df)
        setup_figure()
        fish_plot(*data)

        fig = plt.gcf()
        ax = plt.gca()
        fig.set_size_inches(8.5, 4.2)

        plot_title = title or f"Clonal Evolution Fishplot — {mode.capitalize()}"
        clone_caption = " | ".join(f"ID {i}: {name}" for i, name in enumerate(clone_names))
        ax.set_title(plot_title, fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Therapy Time Step")
        ax.set_ylabel("Tumor Clonal Population (scaled x1000)")
        fig.text(0.5, 0.01, clone_caption, ha="center", fontsize=8.5, color="#334155")
        plt.tight_layout(rect=[0, 0.05, 1, 1])

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        buf.seek(0)
        return buf.read()


def render_fishplot_base64(sim_result: dict, mode: str = "monotherapy", title: str | None = None) -> str:
    """Return a data-URI ready base64 PNG string for direct HTML <img> embedding."""
    png_bytes = render_fishplot_bytes(sim_result, mode=mode, title=title)
    return base64.b64encode(png_bytes).decode("ascii")


def save_fishplot_png(
    sim_result: dict,
    out_path: str | Path,
    mode: str = "monotherapy",
    title: str | None = None,
) -> Path:
    """Save a PyFish clonal fishplot directly to disk."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(render_fishplot_bytes(sim_result, mode=mode, title=title))
    return out


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.parser import parse_mutations
    from core.clones import estimate_clones, simulate_therapy

    muts = parse_mutations("data/cohort/data_mutations.txt")
    counts = muts["sample_id"].value_counts()
    sample_id = counts[counts >= 60].index[-1]
    sample_muts = muts[muts["sample_id"] == sample_id]

    clone_res = estimate_clones(sample_muts)
    sim_res = simulate_therapy(clone_res)

    p1 = save_fishplot_png(
        sim_res,
        f"outputs/{sample_id}_fishplot_monotherapy.png",
        mode="monotherapy",
        title=f"{sample_id} — Continuous Monotherapy (Competitive Release)",
    )
    p2 = save_fishplot_png(
        sim_res,
        f"outputs/{sample_id}_fishplot_rotation.png",
        mode="rotation",
        title=f"{sample_id} — Drug Rotation (Clonal Suppression)",
    )
    print(f"Saved: {p1}")
    print(f"Saved: {p2}")
