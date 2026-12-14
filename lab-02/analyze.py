"""Aggregate simulation runs and generate the figures used in the report."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulate import ALGORITHMS, SCENARIOS, write_csv


NAMES = dict(zip(SCENARIOS, ("Стабильная сеть", "Динамическая сеть", "Массовый отказ")))
METRICS = (
    ("hops", "Хопы", "хопы"),
    ("latency_ms", "Задержка", "мс"),
    ("messages", "Сообщения на поиск", "сообщения"),
    ("routing_entries", "Размер таблицы маршрутизации", "записи на узел"),
    ("success", "Успешные запросы", "%"),
    ("maintenance", "Служебные сообщения", "сообщения на узел в минуту"),
)
COLORS = ("#1B527C", "#BB5508")


def load_csv(path):
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def summarize(requests, states):
    successful = [item for item in requests if int(item["ok"])]
    result = {"total": len(requests), "ok": len(successful)}
    for metric in ("hops", "latency_ms", "messages"):
        values = [int(item[metric]) for item in successful]
        result[metric] = mean(values) if values else None
        result[metric + "_std"] = stdev(values) if len(values) > 1 else None
    result["success"] = 100 * len(successful) / len(requests)
    result["routing_entries"] = mean(float(item["routing_entries"]) for item in states)
    result["routing_entries_std"] = stdev(float(item["routing_entries"]) for item in states) if len(states) > 1 else 0
    result["maintenance"] = (60 * sum(int(item["maintenance_messages"]) for item in states)
                             / sum(int(item["active"]) for item in states))
    return result


def recovery(windows, burst, window_size):
    before = [row for row in windows if burst - 60 <= row["second"] < burst]
    after = [row for row in windows if row["second"] >= burst]
    base = 100 * sum(row["ok"] for row in before) / sum(row["total"] for row in before)
    threshold = base - 0.5
    initial = after[0]["success"]
    if initial >= threshold and after[1]["success"] >= threshold:
        return base, initial, 0, "no_detectable_drop"
    for first, second in zip(after, after[1:]):
        if first["success"] >= threshold and second["success"] >= threshold:
            return base, initial, second["second"] + window_size - burst, "recovered"
    return base, initial, None, "not_recovered"


def figures(folder, summaries, window_groups, counts, recovery_rows, config):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    for metric, title, unit in METRICS:
        fig, ax = plt.subplots(figsize=(8.5, 3.15), layout="constrained")
        for index, (algorithm, color) in enumerate(zip(ALGORITHMS, COLORS)):
            xs = [i + (index - .5) * .34 for i in range(len(SCENARIOS))]
            values = [summaries[scenario, algorithm][metric] for scenario in SCENARIOS]
            bars = ax.bar(xs, values, width=.33, label=algorithm, color=color)
            ax.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=3, fontsize=8)
        ax.set_xticks(range(len(SCENARIOS)), list(NAMES.values()))
        ax.set_ylabel(unit)
        ax.set_title(title, loc="left")
        ax.set_ylim(top=ax.get_ylim()[1] * 1.16)
        ax.grid(axis="y", alpha=.2)
        ax.legend(loc="upper center", ncols=2, frameon=False)
        fig.savefig(folder / f"summary_{metric}.png", dpi=160)
        plt.close(fig)

    for scenario in SCENARIOS:
        fig, axes = plt.subplots(3, 2, figsize=(9, 8), layout="constrained", sharex=True)
        for ax, (metric, title, unit) in zip(axes.flat, METRICS):
            for algorithm, color in zip(ALGORITHMS, COLORS):
                rows = window_groups[scenario, algorithm]
                ax.plot([row["second"] + config["bin_s"] / 2 for row in rows],
                        [row[metric] for row in rows], label=algorithm, color=color)
            if scenario != "stable":
                ax.axvline(config["burst_s"], color="#666666", lw=1, ls="--")
            ax.set_title(title, loc="left")
            ax.set_ylabel(unit)
            ax.grid(alpha=.22)
        axes[0, 0].legend(loc="best", frameon=False)
        for ax in axes[-1, :]:
            ax.set_xlabel("Время моделирования, с")
        fig.suptitle(NAMES[scenario], fontsize=13)
        fig.savefig(folder / f"time_{scenario}.png", dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained", sharey=True)
    for scenario, ax in zip(SCENARIOS, axes):
        for index, (algorithm, color) in enumerate(zip(ALGORITHMS, COLORS)):
            hist = counts[scenario, algorithm]
            total = sum(hist.values())
            ax.bar([hop + (index - .5) * .34 for hop in hist],
                   [100 * value / total for value in hist.values()],
                   width=.34, color=color, label=algorithm)
        ax.set_title(NAMES[scenario], fontsize=9)
        ax.set_xlabel("Хопы")
        ax.grid(axis="y", alpha=.22)
    axes[0].set_ylabel("% успешных запросов")
    axes[-1].legend(frameon=False)
    fig.savefig(folder / "hop_distribution.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 2.95), layout="constrained")
    for index, (algorithm, color) in enumerate(zip(ALGORITHMS, COLORS)):
        rows = [row for row in recovery_rows if row["algorithm"] == algorithm]
        xs = [i + (index - .5) * .34 for i in range(len(rows))]
        values = [r["seconds"] or 0 for r in rows]
        bars = ax.bar(xs, values, .33, color=color, label=algorithm)
        labels = ["без падения" if r["status"] == "no_detectable_drop" else
                  "не восстановился" if r["seconds"] is None else str(r["seconds"]) for r in rows]
        ax.bar_label(bars, labels=labels, padding=4, fontsize=8)
    ax.set_xticks(range(2), [NAMES["churn"], NAMES["burst"]])
    ax.set_ylim(0, max(10, ax.get_ylim()[1] * 1.22))
    ax.set_ylabel("секунды после события")
    ax.set_title("Восстановление успешности", loc="left")
    ax.legend(loc="upper center", frameon=False, ncols=2)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(folder / "recovery.png", dpi=160)
    plt.close(fig)


def analyze(output, config):
    intervals = config["bin_s"]
    lookups, states = defaultdict(list), defaultdict(list)
    lookups_by_window, states_by_window = defaultdict(list), defaultdict(list)
    for record in load_csv(output / "lookups.csv"):
        key = (record["scenario"], record["algorithm"])
        lookups[key].append(record)
        lookups_by_window[*key, int(record["second"]) // intervals].append(record)
    for record in load_csv(output / "state.csv"):
        key = (record["scenario"], record["algorithm"])
        states[key].append(record)
        states_by_window[*key, int(record["second"]) // intervals].append(record)

    summaries, window_groups, counts = {}, {}, {}
    recovery_rows = []
    for key, records in lookups.items():
        assert len(records) == config["lookups"], key
        assert all(int(row["messages"]) >= 0 and
                   int(row["latency_ms"]) <= config["lookup_timeout_ms"] for row in records)
        assert [int(row["id"]) for row in records] == list(range(config["lookups"]))
        scenario, algorithm = key
        summaries[key] = {"scenario": scenario, "algorithm": algorithm, **summarize(records, states[key])}
        counts[key] = Counter(int(row["hops"]) for row in records if int(row["ok"]))
        windows = []
        for i in range(config["duration_s"] // intervals):
            windows.append({"scenario": scenario, "algorithm": algorithm, "second": i * intervals,
                            **summarize(lookups_by_window[*key, i], states_by_window[*key, i])})
        window_groups[key] = windows
        if scenario != "stable":
            base, initial, seconds, status = recovery(windows, config["burst_s"], intervals)
            recovery_rows.append({"scenario": scenario, "algorithm": algorithm, "base_pct": base,
                                  "first_window_pct": initial, "seconds": seconds, "status": status})

    successful_workload = {
        (scenario, algorithm): [(row["id"], row["second"], row["source"], row["key"]) for row in records]
        for (scenario, algorithm), records in lookups.items()
    }
    for scenario in SCENARIOS:
        assert successful_workload[scenario, "Chord"] == successful_workload[scenario, "Ping-pong"]
    for filename, rows in (
        ("summary.csv", list(summaries.values())),
        ("time_windows.csv", [row for group in window_groups.values() for row in group]),
        ("recovery.csv", recovery_rows),
    ):
        write_csv(output / filename, list(rows[0]), (row.values() for row in rows))
    (output / "summary.json").write_text(json.dumps({"summary": list(summaries.values()),
                                                   "recovery": recovery_rows}, indent=2))
    figures(output, summaries, window_groups, counts, recovery_rows, config)


if __name__ == "__main__":
    analyze(Path("results"), json.loads(Path("config.json").read_text()))
