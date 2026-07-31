#!/usr/bin/env python3
"""Exact two-pool gacha analysis with cumulative free-ten-pull rebates.

Budget is measured in paid pulls.  A free ten-pull is granted immediately when
rebate progress reaches 70, 130, 150, 170, 270, 330, 350, or 370.

New-rule variants:
1. Free pulls roll only at the base rate; they count toward neither pity nor
   rebate progress.
2. Free pulls count toward pity, but not rebate progress.
3. Free pulls count toward rebate progress, but not pity.
4. Free pulls count toward both pity and rebate progress.

Every target obtained under the new rule immediately resets current-pool pity,
including a target obtained by a free pull.  Paid pulls always advance pity and
rebate progress.  At pity pull 100 the target probability is exactly 0.5; pity
pull 200 is guaranteed.  Results are exact state-DP calculations, not Monte
Carlo simulations.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

LOCAL_PACKAGES = Path(__file__).resolve().parent / ".python_packages"
if LOCAL_PACKAGES.is_dir():
    sys.path.insert(0, str(LOCAL_PACKAGES))

import matplotlib.pyplot as plt
import numpy as np


BASE_RATE = 0.007
MAX_PAID_BUDGET = 400
PITY_LIMIT = 200
FREE_BATCH_SIZE = 10
REBATE_THRESHOLDS = (70, 130, 150, 170, 270, 330, 350, 370)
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


@dataclass(frozen=True)
class Scenario:
    key: str
    label: str
    color: str
    linestyle: str
    rebate_enabled: bool
    free_counts_pity: bool
    free_counts_rebate: bool


SCENARIOS = (
    Scenario("old", "Old rule", "#4B5563", "--", False, False, False),
    Scenario(
        "new_base", "New · no rebate", "#111827", "-", False, False, False
    ),
    Scenario(
        "draw_only", "Free · draw only", "#D55E00", "-", True, False, False
    ),
    Scenario(
        "pity_only", "Free · + pity", "#009E73", "-", True, True, False
    ),
    Scenario(
        "rebate_only", "Free · + rebate", "#CC79A7", "-", True, False, True
    ),
    Scenario(
        "pity_rebate",
        "Final new rule",
        "#0072B2",
        "-",
        True,
        True,
        True,
    ),
)
PLOT_SCENARIOS = (SCENARIOS[0], SCENARIOS[-1])


def free_pull_schedule(
    rebate_enabled: bool, free_counts_rebate: bool
) -> np.ndarray:
    """Free pulls delivered immediately after each paid pull."""
    schedule = np.zeros(MAX_PAID_BUDGET + 1, dtype=int)
    if not rebate_enabled:
        return schedule

    threshold_index = 0
    rebate_progress = 0
    thresholds = REBATE_THRESHOLDS

    for paid_pull in range(1, MAX_PAID_BUDGET + 1):
        rebate_progress += 1
        pending_free = 0
        if (
            threshold_index < len(thresholds)
            and rebate_progress == thresholds[threshold_index]
        ):
            pending_free += FREE_BATCH_SIZE
            threshold_index += 1

        while pending_free:
            pending_free -= 1
            schedule[paid_pull] += 1
            if free_counts_rebate:
                rebate_progress += 1
                if (
                    threshold_index < len(thresholds)
                    and rebate_progress == thresholds[threshold_index]
                ):
                    pending_free += FREE_BATCH_SIZE
                    threshold_index += 1

    return schedule


def apply_new_rule_pull(
    state: np.ndarray, advances_pity: bool, p: float = BASE_RATE
) -> np.ndarray:
    """Apply one paid/free pull to state[target_count, pity_progress]."""
    updated = np.zeros_like(state)
    updated[2, 0] = state[2].sum()

    for obtained in (0, 1):
        for pity_progress in range(PITY_LIMIT):
            mass = state[obtained, pity_progress]
            if mass == 0:
                continue

            if advances_pity:
                next_pity = pity_progress + 1
                if next_pity == 100:
                    hit_rate = 0.5
                elif next_pity == 200:
                    hit_rate = 1.0
                else:
                    hit_rate = p
                failure_pity = next_pity
            else:
                hit_rate = p
                failure_pity = pity_progress

            updated[obtained + 1, 0] += mass * hit_rate
            if hit_rate < 1.0:
                updated[obtained, failure_pity] += mass * (1.0 - hit_rate)

    return updated


def new_rule_probabilities(scenario: Scenario) -> tuple[np.ndarray, np.ndarray]:
    """Return exact item-count probabilities and free-pull schedule."""
    schedule = free_pull_schedule(
        scenario.rebate_enabled, scenario.free_counts_rebate
    )
    state = np.zeros((3, PITY_LIMIT), dtype=float)
    state[0, 0] = 1.0
    probabilities = np.zeros((MAX_PAID_BUDGET + 1, 3), dtype=float)
    probabilities[0] = state.sum(axis=1)

    for paid_pull in range(1, MAX_PAID_BUDGET + 1):
        state = apply_new_rule_pull(state, advances_pity=True)
        for _ in range(schedule[paid_pull]):
            state = apply_new_rule_pull(
                state, advances_pity=scenario.free_counts_pity
            )
        probabilities[paid_pull] = state.sum(axis=1)

    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-12):
        raise RuntimeError(f"{scenario.key}: probabilities do not sum to 1")
    return probabilities, schedule


def old_rule_probabilities(p: float = BASE_RATE) -> np.ndarray:
    """Old rule: points carry across pools; exchange after pulls 200/400."""
    probabilities = np.zeros((MAX_PAID_BUDGET + 1, 3), dtype=float)
    probabilities[0, 0] = 1.0

    for pull in range(1, MAX_PAID_BUDGET + 1):
        previous = probabilities[pull - 1]
        after_pull = np.zeros(3, dtype=float)
        after_pull[2] = previous[2]
        for obtained in (0, 1):
            after_pull[obtained] += previous[obtained] * (1.0 - p)
            after_pull[obtained + 1] += previous[obtained] * p

        if pull % 200 == 0:
            after_exchange = np.zeros(3, dtype=float)
            after_exchange[1] = after_pull[0]
            after_exchange[2] = after_pull[1] + after_pull[2]
            after_pull = after_exchange
        probabilities[pull] = after_pull

    return probabilities


def acquisition_pmfs(probabilities: np.ndarray) -> np.ndarray:
    """PMFs over paid pulls for obtaining target 1 and target 2."""
    cdf_first = 1.0 - probabilities[:, 0]
    cdf_second = probabilities[:, 2]
    pmfs = np.column_stack(
        (
            np.diff(cdf_first, prepend=0.0),
            np.diff(cdf_second, prepend=0.0),
        )
    )
    pmfs[np.abs(pmfs) < 1e-14] = 0.0
    if np.any(pmfs < 0) or not np.allclose(pmfs.sum(axis=0), 1.0, atol=1e-10):
        raise RuntimeError("Invalid acquisition PMF")
    return pmfs


def distribution_metrics(pmfs: np.ndarray) -> list[dict[str, float | int]]:
    budgets = np.arange(MAX_PAID_BUDGET + 1, dtype=float)
    rows = []
    for target_index in range(2):
        pmf = pmfs[:, target_index]
        mean = float(budgets @ pmf)
        variance = float(((budgets - mean) ** 2) @ pmf)
        cdf = np.cumsum(pmf)
        rows.append(
            {
                "mean": mean,
                "variance": variance,
                "std_dev": variance**0.5,
                "q25": int(np.searchsorted(cdf, 0.25)),
                "q50": int(np.searchsorted(cdf, 0.50)),
                "q75": int(np.searchsorted(cdf, 0.75)),
            }
        )
    return rows


def calculate_all() -> tuple[
    dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]
]:
    probabilities: dict[str, np.ndarray] = {}
    pmfs: dict[str, np.ndarray] = {}
    schedules: dict[str, np.ndarray] = {}

    probabilities["old"] = old_rule_probabilities()
    schedules["old"] = np.zeros(MAX_PAID_BUDGET + 1, dtype=int)

    for scenario in SCENARIOS[1:]:
        probabilities[scenario.key], schedules[scenario.key] = (
            new_rule_probabilities(scenario)
        )

    for scenario in SCENARIOS:
        pmfs[scenario.key] = acquisition_pmfs(probabilities[scenario.key])
    return probabilities, pmfs, schedules


def style_probability_axis(ax: plt.Axes) -> None:
    ax.set_xlim(0, MAX_PAID_BUDGET)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Paid-pull budget")
    ax.set_ylabel("Probability")
    ax.grid(alpha=0.22, linewidth=0.7)


def save_item_count_comparison(
    budgets: np.ndarray,
    probabilities: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharex=True, sharey=True)
    for count, ax in enumerate(axes):
        for scenario in PLOT_SCENARIOS:
            ax.plot(
                budgets,
                probabilities[scenario.key][:, count],
                color=scenario.color,
                linestyle=scenario.linestyle,
                linewidth=2.0,
                label=scenario.label,
            )
        style_probability_axis(ax)
        ax.set_title(f"Exactly {count} distinct target(s)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        ncol=3,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_final_rule_item_count(
    budgets: np.ndarray,
    probabilities: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.8))
    count_colors = ("#6B7280", "#E69F00", "#0072B2")
    final_probabilities = probabilities["pity_rebate"]
    for count, color in enumerate(count_colors):
        ax.plot(
            budgets,
            final_probabilities[:, count],
            color=color,
            linewidth=2.2,
            label=f"Exactly {count}",
        )
    style_probability_axis(ax)
    ax.set_title("Final new rule: number of distinct targets")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_pmf_comparison(
    budgets: np.ndarray,
    pmfs: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), sharex=True)
    for target_index, ax in enumerate(axes):
        for scenario in PLOT_SCENARIOS:
            values = pmfs[scenario.key][:, target_index]
            ax.plot(
                budgets,
                values,
                color=scenario.color,
                linestyle=scenario.linestyle,
                linewidth=1.7,
                label=scenario.label,
            )
        ax.set_xlim(0, MAX_PAID_BUDGET)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Paid pull where target is obtained")
        ax.set_ylabel("Probability mass")
        ax.set_title(f"Target {target_index + 1} acquisition PMF")
        ax.grid(alpha=0.22, linewidth=0.7)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        ncol=3,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_segmented_pmf(
    budgets: np.ndarray,
    pmfs: dict[str, np.ndarray],
    target_index: int,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(15, 10.5))
    handles = []
    labels = []
    for panel_index, (ax, (start, end)) in enumerate(
        zip(axes.flat, PMF_SEGMENTS)
    ):
        mask = (budgets >= start) & (budgets <= end)
        panel_max = 0.0
        for scenario in PLOT_SCENARIOS:
            values = pmfs[scenario.key][mask, target_index]
            (line,) = ax.plot(
                budgets[mask],
                values,
                color=scenario.color,
                linestyle=scenario.linestyle,
                linewidth=1.55,
                label=scenario.label,
            )
            panel_max = max(panel_max, float(values.max()))
            if panel_index == 0:
                handles.append(line)
                labels.append(scenario.label)
        ax.set_xlim(start, end)
        ax.set_ylim(0, panel_max * 1.12 if panel_max > 0 else 1.0)
        ax.set_title(f"Paid pulls {start}–{end}")
        ax.set_xticks((start, (start + end) // 2, end))
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
        ax.grid(alpha=0.22, linewidth=0.7)

    fig.suptitle(f"Segmented PMF: obtaining target {target_index + 1}")
    fig.supxlabel("Paid-pull budget")
    fig.supylabel("Probability mass (local scale per panel)")
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        frameon=False,
        ncol=3,
    )
    fig.tight_layout(rect=(0.03, 0.03, 1, 0.90))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_free_schedule_chart(
    budgets: np.ndarray,
    schedules: dict[str, np.ndarray],
    output_path: Path,
) -> None:
    rebate_count = np.cumsum(schedules["rebate_only"])
    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.step(
        budgets,
        rebate_count,
        where="post",
        linewidth=2.4,
        color="#0072B2",
        label="Cumulative free pulls",
    )
    trigger_budgets = np.flatnonzero(schedules["rebate_only"])
    trigger_totals = rebate_count[trigger_budgets]
    ax.scatter(
        trigger_budgets,
        trigger_totals,
        color="#0072B2",
        s=28,
        zorder=3,
    )
    for paid_budget, total_free in zip(trigger_budgets, trigger_totals):
        ax.annotate(
            str(paid_budget),
            (paid_budget, total_free),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
        )
    ax.set_xlim(0, MAX_PAID_BUDGET)
    ax.set_ylim(0, 85)
    ax.set_xlabel("Paid-pull budget")
    ax.set_ylabel("Cumulative free pulls delivered")
    ax.set_title("Final new rule: cumulative free-pull schedule")
    ax.grid(alpha=0.22, linewidth=0.7)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_metrics_csv(
    output_path: Path, pmfs: dict[str, np.ndarray]
) -> list[tuple[Scenario, list[dict[str, float | int]]]]:
    results = []
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "scenario",
                "target_number",
                "mean_paid_pulls",
                "variance",
                "std_dev",
                "q25",
                "q50",
                "q75",
            ]
        )
        for scenario in SCENARIOS:
            metrics = distribution_metrics(pmfs[scenario.key])
            results.append((scenario, metrics))
            for target_index, row in enumerate(metrics, start=1):
                writer.writerow(
                    [
                        scenario.key,
                        target_index,
                        row["mean"],
                        row["variance"],
                        row["std_dev"],
                        row["q25"],
                        row["q50"],
                        row["q75"],
                    ]
                )
    return results


def write_probability_csv(
    output_path: Path,
    probabilities: dict[str, np.ndarray],
    pmfs: dict[str, np.ndarray],
    schedules: dict[str, np.ndarray],
) -> None:
    header = ["paid_budget"]
    for scenario in SCENARIOS:
        header.extend(
            [
                f"{scenario.key}_exactly_0",
                f"{scenario.key}_exactly_1",
                f"{scenario.key}_exactly_2",
                f"{scenario.key}_first_target_pmf",
                f"{scenario.key}_second_target_pmf",
                f"{scenario.key}_free_pulls_at_budget",
                f"{scenario.key}_cumulative_free_pulls",
            ]
        )

    cumulative_schedules = {
        key: np.cumsum(value) for key, value in schedules.items()
    }
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for budget in range(MAX_PAID_BUDGET + 1):
            row: list[float | int] = [budget]
            for scenario in SCENARIOS:
                row.extend(probabilities[scenario.key][budget].tolist())
                row.extend(pmfs[scenario.key][budget].tolist())
                row.append(int(schedules[scenario.key][budget]))
                row.append(int(cumulative_schedules[scenario.key][budget]))
            writer.writerow(row)


def write_schedule_csv(
    output_path: Path, schedules: dict[str, np.ndarray]
) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "paid_budget",
                "free_not_counted_at_budget",
                "free_not_counted_cumulative",
                "free_counted_at_budget",
                "free_counted_cumulative",
            ]
        )
        base = schedules["draw_only"]
        counted = schedules["rebate_only"]
        for budget in range(MAX_PAID_BUDGET + 1):
            writer.writerow(
                [
                    budget,
                    int(base[budget]),
                    int(base[: budget + 1].sum()),
                    int(counted[budget]),
                    int(counted[: budget + 1].sum()),
                ]
            )


def write_summary(
    output_path: Path,
    metric_results: list[
        tuple[Scenario, list[dict[str, float | int]]]
    ],
    schedules: dict[str, np.ndarray],
) -> None:
    lines = [
        "Rebate gacha exact results (budget = paid pulls)",
        "=================================================",
        "",
        (
            "Scenario                          E[T1]     E[T2]   "
            "Var(T1)   Var(T2)  Q50(T1) Q50(T2)"
        ),
    ]
    for scenario, metrics in metric_results:
        one, two = metrics
        lines.append(
            f"{scenario.label:<32} "
            f"{one['mean']:>8.3f} {two['mean']:>9.3f} "
            f"{one['variance']:>9.3f} {two['variance']:>9.3f} "
            f"{one['q50']:>8} {two['q50']:>8}"
        )

    base_paid_triggers = np.flatnonzero(schedules["draw_only"]).tolist()
    counted_paid_triggers = np.flatnonzero(
        schedules["rebate_only"]
    ).tolist()
    lines.extend(
        [
            "",
            f"Paid-pull triggers when free pulls do NOT count: {base_paid_triggers}",
            f"Paid-pull triggers when free pulls DO count:     {counted_paid_triggers}",
            "",
            "Free pulls that hit a target always reset pity immediately.",
            (
                "A free pull not counted toward pity rolls only at the base "
                "target rate and leaves pity unchanged on failure."
            ),
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "results_rebate"
    output_dir.mkdir(parents=True, exist_ok=True)
    budgets = np.arange(MAX_PAID_BUDGET + 1)
    probabilities, pmfs, schedules = calculate_all()

    save_item_count_comparison(
        budgets,
        probabilities,
        output_dir / "item_count_comparison_facets.png",
    )
    save_final_rule_item_count(
        budgets,
        probabilities,
        output_dir / "final_new_item_count.png",
    )
    save_pmf_comparison(
        budgets, pmfs, output_dir / "acquisition_pmf_comparison.png"
    )
    save_segmented_pmf(
        budgets, pmfs, 0, output_dir / "first_target_pmf_segmented.png"
    )
    save_segmented_pmf(
        budgets, pmfs, 1, output_dir / "second_target_pmf_segmented.png"
    )
    save_free_schedule_chart(
        budgets, schedules, output_dir / "free_pull_schedule.png"
    )

    metric_results = write_metrics_csv(
        output_dir / "summary_metrics.csv", pmfs
    )
    write_probability_csv(
        output_dir / "probability_curves_rebate.csv",
        probabilities,
        pmfs,
        schedules,
    )
    write_schedule_csv(output_dir / "free_pull_schedule.csv", schedules)
    write_summary(
        output_dir / "summary.txt", metric_results, schedules
    )
    print((output_dir / "summary.txt").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
