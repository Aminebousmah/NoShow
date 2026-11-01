"""Figures of the README, regenerated from the reports."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from noshow.overbooking import optimise

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
BLUE, ORANGE = "#2a78d6", "#eb6834"
REPORTS = Path("reports")
FIGURES = REPORTS / "figures"
FEATURE_LABELS = {
    "deposit_type": "Type de dépôt",
    "lead_time": "Délai de réservation",
    "market_segment": "Segment",
    "is_repeated_guest": "Client fidèle",
    "previous_cancellations": "Annulations passées",
    "previous_bookings_not_canceled": "Séjours passés honorés",
    "total_of_special_requests": "Demandes spéciales",
    "required_car_parking_spaces": "Parking demandé",
    "adr": "Prix moyen",
    "customer_type": "Type de client",
    "hotel_type": "Gamme de l'hôtel",
}


def _axes(width: float = 7.6, height: float = 4.0) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=(width, height), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig: plt.Figure, ax: plt.Axes, title: str, name: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def calibration_figure() -> None:
    fig, ax = _axes(5.6, 4.6)
    ax.plot([0, 1], [0, 1], color="#c3c2b7", linewidth=1, label="Calibration parfaite")
    series = (("group", "Groupe fictif", BLUE), ("hbd", "Jeu public (hôtels réels)", ORANGE))
    for dataset, label, color in series:
        table = pd.read_csv(REPORTS / f"calibration_{dataset}.csv")
        ax.plot(table["predicted"], table["observed"], "-o", color=color, linewidth=2,
                markersize=6, markeredgecolor=SURFACE, label=label)
    ax.set_xlabel("Probabilité prédite", color=MUTED)
    ax.set_ylabel("Fréquence observée", color=MUTED)
    ax.legend(frameon=False, labelcolor=MUTED, fontsize=9)
    _save(fig, ax, "Calibration sur le jeu de test", "calibration.png")


def shap_figure() -> None:
    table = pd.read_csv(REPORTS / "shap_global.csv").head(8).iloc[::-1]
    fig, ax = _axes(7.0, 3.8)
    ax.grid(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    labels = [FEATURE_LABELS.get(f, f) for f in table["feature"]]
    ax.barh(labels, table["mean_abs_shap"], color=BLUE, height=0.55)
    ax.set_xlabel("|SHAP| moyen (log-odds)", color=MUTED)
    _save(fig, ax, "Ce qui fait bouger le risque d'annulation", "shap_global.png")


def policy_figure() -> None:
    table = pd.read_csv(REPORTS / "policy_comparison_test.csv")
    table = table[(table["walk_cost"] == 150.0) & (table["policy"] != "none")].iloc[::-1]
    fig, ax = _axes(7.6, 3.4)
    ax.grid(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.barh(table["label"], table["gain_vs_none_pct"], color=BLUE, height=0.55)
    ax.axvline(0, color="#c3c2b7", linewidth=1)
    rows = zip(table["gain_vs_none_pct"], table["walked"], strict=True)
    for y, (value, walked) in enumerate(rows):
        ax.annotate(f"{value:+.2f} %, {walked:.0f} délogés", (value, y), xytext=(6, 0),
                    textcoords="offset points", va="center", ha="left", color=INK, fontsize=9)
    ax.set_xlim(0, table["gain_vs_none_pct"].max() * 1.65)
    ax.set_xlabel("Revenu net vs pas de surbooking (%)", color=MUTED)
    _save(fig, ax, "Gain de revenu rejoué, délogement à 150 €", "policy_gain.png")


def curve_figure() -> None:
    fig, ax = _axes(7.2, 3.8)
    p = np.full(100, 0.17)
    for cost, color in ((75.0, BLUE), (300.0, ORANGE)):
        decision = optimise(p, 100, 110.0, cost, max_k=15)
        label = f"Délogement à {cost:.0f} €"
        ax.plot(range(16), decision.curve, color=color, linewidth=2, label=label)
        ax.plot([decision.k], [decision.curve[decision.k]], "o", color=color, markersize=8,
                markeredgecolor=SURFACE)
    ax.set_xlabel("Chambres survendues (k)", color=MUTED)
    ax.set_ylabel("Revenu attendu (€)", color=MUTED)
    ax.legend(frameon=False, labelcolor=MUTED, fontsize=9)
    _save(fig, ax, "Revenu attendu selon k, 100 chambres, 110 € la nuit", "revenue_curve.png")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    calibration_figure()
    shap_figure()
    policy_figure()
    curve_figure()


if __name__ == "__main__":
    main()
