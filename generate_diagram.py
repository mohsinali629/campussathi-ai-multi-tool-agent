"""Generate the LangGraph diagram (Mermaid source + polished PNG)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from campus_agent import build_graph

BASE = Path(__file__).resolve().parent


def main() -> None:
    app = build_graph()
    mermaid = app.get_graph().draw_mermaid()
    (BASE / "graph_diagram.mmd").write_text(mermaid, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(14, 7.2))
    fig.patch.set_facecolor("#071426")
    ax.set_facecolor("#071426")
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    ax.text(7, 6.85, "CampusSathi AI - LangGraph Workflow", ha="center",
            fontsize=19, fontweight="bold", color="white")
    ax.text(7, 6.45, "Guardrail  ->  Agent  ->  Allowlisted Tools  ->  Screened Results  ->  Answer / Safe Fallback",
            ha="center", fontsize=10.5, color="#9fd8d2")

    boxes = {
        "START": (0.5, 3.4, 1.5, 0.9, "#123a5f", "START"),
        "guardrail": (2.6, 3.4, 2.0, 0.9, "#7c2d4e", "GUARDRAIL\nforbidden-action check"),
        "agent": (5.3, 3.4, 2.0, 0.9, "#0f766e", "AGENT\nmock model + bound tools\nturn counter (max 4)"),
        "tools": (8.0, 3.4, 2.2, 0.9, "#155e75", "TOOLS (ToolNode)\n13 allowlisted tools\noutput injection screening"),
        "END": (11.4, 3.4, 1.5, 0.9, "#123a5f", "END\nfinal answer"),
        "fallback": (5.3, 1.0, 2.6, 0.9, "#92400e", "FALLBACK\nblocked / unknown tool /\nturn limit reached"),
    }
    for x, y, w, h, colour, label in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.16",
                                    facecolor=colour, edgecolor="#67e8f9", linewidth=1.4))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="white")

    def arrow(start, end, label="", label_xy=None, rad=0.0, colour="#67e8f9"):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=17,
                                     linewidth=1.8, color=colour,
                                     connectionstyle=f"arc3,rad={rad}"))
        if label and label_xy:
            ax.text(*label_xy, label, ha="center", fontsize=8.5, color="#dbeafe",
                    bbox=dict(boxstyle="round,pad=0.25", facecolor="#0b2440", edgecolor="none"))

    arrow((2.0, 3.85), (2.6, 3.85))
    arrow((4.6, 3.85), (5.3, 3.85), "allowed", (4.95, 4.28))
    arrow((7.3, 3.85), (8.0, 3.85), "tool calls", (7.65, 4.28))
    arrow((9.1, 4.3), (6.3, 4.3), "screened results (loop, max 4 turns)", (7.7, 4.72), rad=0.22)
    arrow((7.3, 3.55), (11.4, 3.55), "direct / final answer", (10.55, 3.18))
    arrow((3.6, 3.4), (5.6, 1.9), "forbidden", (4.15, 2.45), colour="#fda4af")
    arrow((6.3, 3.4), (6.3, 1.9), "unknown tool", (6.95, 2.65), colour="#fcd34d")
    arrow((9.1, 3.4), (7.6, 1.9), "turn limit", (8.05, 2.72), colour="#fcd34d")
    arrow((7.9, 1.45), (11.7, 3.4), "safe message", (10.35, 2.05), rad=-0.18)

    ax.text(7, 0.38, "State: messages + turn_count + tool_trace + status + blocked_reason   |   "
                     "Recursion limit also enforced at invoke time",
            ha="center", fontsize=9, color="#bfdbfe")
    fig.tight_layout()
    fig.savefig(BASE / "graph_diagram.png", dpi=220, facecolor=fig.get_facecolor())
    print("Wrote graph_diagram.png and graph_diagram.mmd")
    print(mermaid)


if __name__ == "__main__":
    main()
