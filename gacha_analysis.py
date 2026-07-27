#!/usr/bin/env python3
"""Exact analysis of the two-pool gacha rules described by the user.

Model assumptions
-----------------
1. The player finishes pool 1 before entering pool 2.
2. Each pool has one distinct target and the same base per-pull rate p=0.007.
3. Old-rule points carry over when the player obtains a target and switches
   pools. New-rule pity progress resets immediately after obtaining a target.
4. Old rule: every pull uses the base rate. At pulls 200 and 400, the player
   additionally exchanges 200 points for the current pool's target. Therefore,
   pull 200 can produce the first target naturally and the second by exchange.
5. New rule: within each pool's pity cycle, pull 100 has target probability
   exactly 0.5 and pull 200 is guaranteed; all other pulls use the base rate.
   Obtaining the current target starts the next pool at pity progress zero.

No Monte Carlo simulation is used: all probabilities are computed exactly
(up to floating-point precision) from discrete probability mass functions.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

# Keep third-party packages local to this analysis folder.
LOCAL_PACKAGES = Path(__file__).resolve().parent / ".python_packages"
if LOCAL_PACKAGES.is_dir():
    sys.path.insert(0, str(LOCAL_PACKAGES))

import matplotlib.pyplot as plt
import numpy as np


BASE_RATE = 0.007
MAX_PULLS_PER_POOL = 200
MAX_BUDGET = 2 * MAX_PULLS_PER_POOL
PMF_SEGMENTS = (
    (0, 25),
    (25, 75),
    (75, 125),
    (125, 175),
    (175, 225),
    (225, 275),
    (275, 325),
    (325, 375),
    (375, 400),
)


def new_rule_completion_pmf(p: float = BASE_RATE) -> np.ndarray:
    """PMF of one pool under the new rule, whose pity resets on target."""
    pmf = np.zeros(MAX_PULLS_PER_POOL + 1, dtype=float)
    survival = 1.0
    for pull in range(1, MAX_PULLS_PER_POOL + 1):
        if pull == 100:
            hit_rate = 0.5
        elif pull == 200:
            hit_rate = 1.0
        else:
            hit_rate = p
        pmf[pull] = survival * hit_rate
        survival *= 1.0 - hit_rate
    if not np.isclose(pmf.sum(), 1.0, atol=1e-12):
        raise RuntimeError("New-rule completion PMF does not sum to 1")
    return pmf


def old_rule_probabilities(p: float = BASE_RATE) -> np.ndarray:
    """Old-rule DP with points retained across the pool switch."""
    probabilities = np.zeros((MAX_BUDGET + 1, 3), dtype=float)
    probabilities[0, 0] = 1.0

    for pull in range(1, MAX_BUDGET + 1):
        previous = probabilities[pull - 1]
        after_pull = np.zeros(3, dtype=float)

        for obtained, mass in enumerate(previous):
            if obtained == 2:
                after_pull[2] += mass
            else:
                after_pull[obtained] += mass * (1.0 - p)
                after_pull[obtained + 1] += mass * p

        # Thus at pull 200, a natural first target can be followed immediately
        # by exchanging points for the second target.
        if pull % 200 == 0:
            after_exchange = np.zeros(3, dtype=float)
            after_exchange[1] = after_pull[0]
            after_exchange[2] = after_pull[1] + after_pull[2]
            after_pull = after_exchange

        probabilities[pull] = after_pull

    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-12):
        raise RuntimeError("Old-rule state probabilities do not sum to 1")
    return probabilities


def new_rule_probabilities(p: float = BASE_RATE) -> np.ndarray:
    """New-rule probabilities from two independent reset pity cycles."""
    one_target_pmf = new_rule_completion_pmf(p)
    two_target_pmf = np.convolve(one_target_pmf, one_target_pmf)
    first_cdf = np.cumsum(one_target_pmf)
    second_cdf = np.cumsum(two_target_pmf)
    probabilities = np.zeros((MAX_BUDGET + 1, 3), dtype=float)
    for budget in range(MAX_BUDGET + 1):
        p_at_least_one = first_cdf[min(budget, len(first_cdf) - 1)]
        p_two = second_cdf[min(budget, len(second_cdf) - 1)]
        probabilities[budget] = (
            1.0 - p_at_least_one,
            p_at_least_one - p_two,
            p_two,
        )
    return probabilities


def item_count_probabilities(
    rule: str, p: float = BASE_RATE
) -> np.ndarray:
    if rule == "old":
        return old_rule_probabilities(p)
    if rule == "new":
        return new_rule_probabilities(p)
    raise ValueError(f"Unknown rule: {rule}")


def expected_pulls(probabilities: np.ndarray) -> tuple[float, float]:
    """E[T_k] = sum_{b>=0} P(T_k > b), with T_2 <= 400 here."""
    expected_one = float(np.sum(probabilities[:-1, 0]))
    expected_two = float(np.sum(probabilities[:-1, 0] + probabilities[:-1, 1]))
    return expected_one, expected_two


def acquisition_pmfs(probabilities: np.ndarray) -> np.ndarray:
    """Columns are PMFs of the pull where target 1 and target 2 are obtained."""
    cdf_first = 1.0 - probabilities[:, 0]
    cdf_second = probabilities[:, 2]
    pmfs = np.column_stack(
        (
            np.diff(cdf_first, prepend=0.0),
            np.diff(cdf_second, prepend=0.0),
        )
    )
    pmfs[np.abs(pmfs) < 1e-14] = 0.0
    if np.any(pmfs < 0) or not np.allclose(pmfs.sum(axis=0), 1.0, atol=1e-12):
        raise RuntimeError("Acquisition PMFs are invalid")
    return pmfs


def style_axes(ax: plt.Axes) -> None:
    ax.set_xlim(0, MAX_BUDGET)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Pull budget")
    ax.set_ylabel("Probability")
    ax.grid(alpha=0.22, linewidth=0.7)


def style_pmf_axes(ax: plt.Axes) -> None:
    ax.set_xlim(0, MAX_BUDGET)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Pull number")
    ax.set_ylabel("Probability mass")
    ax.grid(alpha=0.22, linewidth=0.7)


def plot_pmf_series(
    ax: plt.Axes,
    budgets: np.ndarray,
    pmf: np.ndarray,
    *,
    color: str,
    label: str,
    linestyle: str = "-",
) -> None:
    ax.vlines(
        budgets[1:],
        0,
        pmf[1:],
        color=color,
        alpha=0.18,
        linewidth=0.6,
    )
    ax.plot(
        budgets,
        pmf,
        color=color,
        linewidth=1.8,
        linestyle=linestyle,
        label=label,
    )


def save_rule_pmf_chart(
    budgets: np.ndarray,
    pmfs: np.ndarray,
    rule_name: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_pmf_series(
        ax,
        budgets,
        pmfs[:, 0],
        color="#E69F00",
        label="1st target acquisition time",
    )
    plot_pmf_series(
        ax,
        budgets,
        pmfs[:, 1],
        color="#0072B2",
        label="2nd target acquisition time",
    )
    style_pmf_axes(ax)
    ax.set_title(f"{rule_name} rule: acquisition-time PMFs")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_target_pmf_comparison(
    budgets: np.ndarray,
    old_pmfs: np.ndarray,
    new_pmfs: np.ndarray,
    target_index: int,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_pmf_series(
        ax,
        budgets,
        old_pmfs[:, target_index],
        color="#D55E00",
        label="Old rule",
        linestyle="--",
    )
    plot_pmf_series(
        ax,
        budgets,
        new_pmfs[:, target_index],
        color="#009E73",
        label="New rule",
    )
    style_pmf_axes(ax)
    ax.set_title(f"PMF of obtaining target {target_index + 1}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_all_pmf_overlay(
    budgets: np.ndarray,
    old_pmfs: np.ndarray,
    new_pmfs: np.ndarray,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.5))
    colors = ("#E69F00", "#0072B2")
    for target_index, color in enumerate(colors):
        plot_pmf_series(
            ax,
            budgets,
            old_pmfs[:, target_index],
            color=color,
            label=f"Old · target {target_index + 1}",
            linestyle="--",
        )
        plot_pmf_series(
            ax,
            budgets,
            new_pmfs[:, target_index],
            color=color,
            label=f"New · target {target_index + 1}",
        )
    style_pmf_axes(ax)
    ax.set_title("Old vs new rules: all acquisition-time PMFs")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_segmented_pmf_chart(
    budgets: np.ndarray,
    series: list[tuple[str, np.ndarray, str, str]],
    title: str,
    output_path: Path,
) -> None:
    """Nine locally scaled PMF panels for the requested pull intervals."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 10.5))
    handles = []
    labels = []

    for panel_index, (ax, (start, end)) in enumerate(
        zip(axes.flat, PMF_SEGMENTS)
    ):
        mask = (budgets >= start) & (budgets <= end)
        panel_budgets = budgets[mask]
        panel_max = 0.0

        for label, values, color, linestyle in series:
            panel_values = values[mask]
            ax.vlines(
                panel_budgets,
                0,
                panel_values,
                color=color,
                alpha=0.15,
                linewidth=0.55,
            )
            (line,) = ax.plot(
                panel_budgets,
                panel_values,
                color=color,
                linestyle=linestyle,
                linewidth=1.7,
                label=label,
            )
            panel_max = max(panel_max, float(panel_values.max()))
            if panel_index == 0:
                handles.append(line)
                labels.append(label)

        ax.set_xlim(start, end)
        ax.set_ylim(0, panel_max * 1.12 if panel_max > 0 else 1.0)
        ax.set_title(f"Pulls {start}–{end}")
        ax.set_xticks((start, (start + end) // 2, end))
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        ax.grid(alpha=0.22, linewidth=0.7)

    fig.suptitle(title)
    fig.supxlabel("Pull number")
    fig.supylabel("Probability mass (local scale per panel)")
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        frameon=False,
        ncol=min(4, len(labels)),
    )
    fig.tight_layout(rect=(0.03, 0.03, 1.0, 0.91))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_rule_chart(
    budgets: np.ndarray,
    probabilities: np.ndarray,
    rule_name: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ("#6B7280", "#E69F00", "#0072B2")
    for count, color in enumerate(colors):
        ax.plot(
            budgets,
            probabilities[:, count],
            color=color,
            linewidth=2.2,
            label=f"Exactly {count} target(s)",
        )
    style_axes(ax)
    ax.set_title(f"{rule_name} rule: exact number of distinct targets")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_item_chart(
    budgets: np.ndarray,
    old_probs: np.ndarray,
    new_probs: np.ndarray,
    count: int,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        budgets,
        old_probs[:, count],
        linewidth=2.2,
        color="#D55E00",
        label="Old rule",
    )
    ax.plot(
        budgets,
        new_probs[:, count],
        linewidth=2.2,
        color="#009E73",
        label="New rule",
    )
    style_axes(ax)
    ax.set_title(f"Probability of exactly {count} distinct target(s)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_overlay_chart(
    budgets: np.ndarray,
    old_probs: np.ndarray,
    new_probs: np.ndarray,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.5))
    colors = ("#6B7280", "#E69F00", "#0072B2")
    for count, color in enumerate(colors):
        ax.plot(
            budgets,
            old_probs[:, count],
            color=color,
            linewidth=2.0,
            linestyle="--",
            label=f"Old · exactly {count}",
        )
        ax.plot(
            budgets,
            new_probs[:, count],
            color=color,
            linewidth=2.4,
            linestyle="-",
            label=f"New · exactly {count}",
        )
    style_axes(ax)
    ax.set_title("Old vs new rules (all curves overlaid)")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_csv(
    output_path: Path,
    old_probs: np.ndarray,
    new_probs: np.ndarray,
    old_pmfs: np.ndarray,
    new_pmfs: np.ndarray,
) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "budget",
                "old_exactly_0",
                "old_exactly_1",
                "old_exactly_2",
                "new_exactly_0",
                "new_exactly_1",
                "new_exactly_2",
                "old_first_target_pmf",
                "old_second_target_pmf",
                "new_first_target_pmf",
                "new_second_target_pmf",
            ]
        )
        for budget in range(MAX_BUDGET + 1):
            writer.writerow(
                [
                    budget,
                    *old_probs[budget].tolist(),
                    *new_probs[budget].tolist(),
                    *old_pmfs[budget].tolist(),
                    *new_pmfs[budget].tolist(),
                ]
            )


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    budgets = np.arange(MAX_BUDGET + 1)
    old_probs = item_count_probabilities("old")
    new_probs = item_count_probabilities("new")
    old_pmfs = acquisition_pmfs(old_probs)
    new_pmfs = acquisition_pmfs(new_probs)
    old_expectation = expected_pulls(old_probs)
    new_expectation = expected_pulls(new_probs)

    save_rule_chart(budgets, old_probs, "Old", output_dir / "old_rule_curves.png")
    save_rule_chart(budgets, new_probs, "New", output_dir / "new_rule_curves.png")
    for count in range(3):
        save_item_chart(
            budgets,
            old_probs,
            new_probs,
            count,
            output_dir / f"exactly_{count}_comparison.png",
        )
    save_overlay_chart(
        budgets, old_probs, new_probs, output_dir / "all_curves_overlay.png"
    )
    save_rule_pmf_chart(budgets, old_pmfs, "Old", output_dir / "old_rule_pmf.png")
    save_rule_pmf_chart(budgets, new_pmfs, "New", output_dir / "new_rule_pmf.png")
    save_target_pmf_comparison(
        budgets,
        old_pmfs,
        new_pmfs,
        0,
        output_dir / "first_target_pmf_comparison.png",
    )
    save_target_pmf_comparison(
        budgets,
        old_pmfs,
        new_pmfs,
        1,
        output_dir / "second_target_pmf_comparison.png",
    )
    save_all_pmf_overlay(
        budgets, old_pmfs, new_pmfs, output_dir / "all_pmf_overlay.png"
    )
    save_segmented_pmf_chart(
        budgets,
        [
            ("Old · target 1", old_pmfs[:, 0], "#E69F00", "--"),
            ("Old · target 2", old_pmfs[:, 1], "#0072B2", "--"),
        ],
        "Old rule: segmented acquisition-time PMFs",
        output_dir / "old_rule_pmf_segmented.png",
    )
    save_segmented_pmf_chart(
        budgets,
        [
            ("New · target 1", new_pmfs[:, 0], "#E69F00", "-"),
            ("New · target 2", new_pmfs[:, 1], "#0072B2", "-"),
        ],
        "New rule: segmented acquisition-time PMFs",
        output_dir / "new_rule_pmf_segmented.png",
    )
    save_segmented_pmf_chart(
        budgets,
        [
            ("Old · target 1", old_pmfs[:, 0], "#E69F00", "--"),
            ("New · target 1", new_pmfs[:, 0], "#E69F00", "-"),
            ("Old · target 2", old_pmfs[:, 1], "#0072B2", "--"),
            ("New · target 2", new_pmfs[:, 1], "#0072B2", "-"),
        ],
        "Old vs new rules: segmented acquisition-time PMFs",
        output_dir / "all_pmf_segmented.png",
    )
    write_csv(
        output_dir / "probability_curves.csv",
        old_probs,
        new_probs,
        old_pmfs,
        new_pmfs,
    )

    summary = (
        "Exact expected pull counts\n"
        "==========================\n"
        f"Old rule, 1 target: {old_expectation[0]:.6f}\n"
        f"Old rule, 2 distinct targets: {old_expectation[1]:.6f}\n"
        f"New rule, 1 target: {new_expectation[0]:.6f}\n"
        f"New rule, 2 distinct targets: {new_expectation[1]:.6f}\n"
        "\n"
        "Assumptions: old-rule points carry across a pool switch; new-rule "
        "pity resets immediately after obtaining a target. Under the new rule, "
        "pull 100 has target probability exactly 0.5 and pull 200 is guaranteed.\n"
    )
    (output_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")


if __name__ == "__main__":
    main()
