"""Benchmark du multithreading de my_torch (bonus).

Compare le temps d'une epoch entre :
  - avant  : le code d'avant le multithreading (commit b62b232), compile en -O2 ;
  - o2     : le code actuel compile en -O2, avec MYTORCH_THREADS = 1, 2, 4, 8 ;
  - native : le code actuel compile avec ARCH=-march=native.

Usage :
  python3 bench_threads.py               trace le graphique depuis results/threads.csv
  python3 bench_threads.py --run         refait les mesures (~10 min) puis trace le graphique

Les versions sont lancees a tour de role (round 1 : avant, 1T, 2T..., round 2 : ...) pour que
les variations de frequence du CPU (batterie, chauffe) touchent toutes les versions pareil.
"""

import argparse
import csv
import random
import re
import shutil
import subprocess
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
REPO = ROOT.parent
RUNS = BENCH / "runs" / "threads"
CSV_PATH = BENCH / "results" / "threads.csv"
FIGURE = BENCH / "figures" / "threads_speedup.png"
BASELINE_COMMIT = "b62b232"
SUBSET_SIZE = 60000
SEED = 42

TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
BASE_GREY = "#8a8984"
COLORS = {"o2": "#2a78d6", "native": "#eb6834"}
NAMES = {"o2": "actuel (-O2)", "native": "actuel (-march=native)"}


def build(name, source_commit=None, arch=""):
    """Copie le bonus (commit donne ou etat actuel) dans runs/threads/<name> et le compile."""
    target = RUNS / name
    shutil.rmtree(target, ignore_errors=True)
    (target / "bonus").mkdir(parents=True)
    if source_commit:
        archive = subprocess.run(["git", "archive", source_commit, "bonus"], cwd=REPO, check=True, capture_output=True)
        subprocess.run(["tar", "-x", "-C", str(target)], input=archive.stdout, check=True)
    else:
        for item in ("Makefile", "includes", "src"):
            copy = shutil.copytree if (ROOT / item).is_dir() else shutil.copy
            copy(ROOT / item, target / "bonus" / item)
    (target / "lib").symlink_to(REPO / "lib")
    subprocess.run(["make", "-j8", f"ARCH={arch}"], cwd=target / "bonus", check=True, capture_output=True)
    return target / "bonus" / "my_torch_analyzer"


def make_network(name, epochs):
    """Genere un reseau vierge avec la config finale, sans early stopping."""
    config = (ROOT / "benchmarks" / "configs" / "final_network.conf").read_text()
    config = re.sub(r"epochs = \d+", f"epochs = {epochs}", config)
    config = re.sub(r"patience = \d+", "patience = 0", config)
    (RUNS / f"{name}.conf").write_text(config)
    subprocess.run([str(ROOT / "my_torch_generator"), f"{name}.conf", "1"], cwd=RUNS, check=True)
    return RUNS / f"{name}_1.nn"


def epoch_seconds(analyzer, network, data, threads, epoch):
    """Lance un entrainement et renvoie la duree de l'epoch demandee."""
    output = subprocess.run(
        [str(analyzer), "--train", "--save", str(RUNS / "out.nn"), str(network), str(data)],
        env={"MYTORCH_THREADS": str(threads), "PATH": "/usr/bin:/bin"},
        check=True, capture_output=True, text=True,
    ).stdout
    return float(re.search(rf"epoch {epoch}/\d+ .* - ([\d.]+)s", output).group(1))


def run_benchmark(rounds):
    RUNS.mkdir(parents=True, exist_ok=True)
    subprocess.run(["make", "-j8"], cwd=ROOT, check=True, capture_output=True)
    analyzers = {
        "avant": build("avant", BASELINE_COMMIT),
        "o2": ROOT / "my_torch_analyzer",
        "native": build("native", arch="-march=native"),
    }
    lines = [line for path in sorted((REPO / "dataset").glob("**/*.txt")) for line in path.read_text().splitlines() if line.strip()]
    random.Random(SEED).shuffle(lines)
    subset, full = RUNS / "subset.txt", RUNS / "full.txt"
    subset.write_text("\n".join(lines[:SUBSET_SIZE]) + "\n")
    full.write_text("\n".join(lines) + "\n")
    subset_net, full_net = make_network("subset", 2), make_network("full", 1)

    plan = [("avant", 1), ("o2", 1), ("o2", 2), ("o2", 4), ("o2", 8), ("native", 4), ("native", 8)]
    rows = []
    for round_index in range(1, rounds + 1):
        for variant, threads in plan:
            seconds = epoch_seconds(analyzers[variant], subset_net, subset, threads, 2)
            rows.append(["subset", variant, threads, round_index, seconds])
            print(f"round {round_index} {variant} {threads}T : {seconds}s")
    for variant, threads in [("avant", 1), ("o2", 8), ("o2", 4), ("native", 4)]:
        seconds = epoch_seconds(analyzers[variant], full_net, full, threads, 1)
        rows.append(["full", variant, threads, 1, seconds])
        print(f"dataset complet {variant} {threads}T : {seconds}s")

    with CSV_PATH.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["dataset", "variant", "threads", "round", "seconds"])
        writer.writerows(sorted(rows, key=lambda row: row[0] != "full"))


def load_results():
    with CSV_PATH.open() as file:
        return [{**row, "threads": int(row["threads"]), "seconds": float(row["seconds"])} for row in csv.DictReader(file)]


def style_axis(axis):
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID)
    axis.tick_params(colors=MUTED, labelsize=9)
    axis.grid(color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)


def plot_full_epoch(axis, results):
    """Barres : temps d'une epoch sur le dataset complet, avec le gain par rapport a avant."""
    full = [row for row in results if row["dataset"] == "full"]
    reference = next(row["seconds"] for row in full if row["variant"] == "avant")
    full.sort(key=lambda row: -row["seconds"])
    labels, values, colors = [], [], []
    for row in full:
        if row["variant"] == "avant":
            labels.append("avant le multithreading")
            colors.append(BASE_GREY)
        else:
            flags = "-march=native" if row["variant"] == "native" else "-O2"
            default = " (défaut)" if row["variant"] == "o2" and row["threads"] == 8 else ""
            labels.append(f"{row['threads']} threads, {flags}{default}")
            colors.append(COLORS[row["variant"]])
        values.append(row["seconds"])

    positions = range(len(values))
    axis.barh(positions, values, color=colors, height=0.6, edgecolor="white", linewidth=2)
    axis.set_yticks(list(positions), labels, color=TEXT, fontsize=9)
    axis.invert_yaxis()
    for position, value in zip(positions, values):
        gain = "" if value == reference else f"   ×{reference / value:.1f}"
        axis.text(value + 1, position, f"{value:.1f} s{gain}", va="center", color=TEXT, fontsize=9)
    axis.set_xlim(0, reference * 1.3)
    axis.set_xlabel("secondes pour une epoch", color=MUTED, fontsize=9)
    axis.set_title("Une epoch sur le dataset complet (650 718 positions)", color=TEXT, fontsize=11, loc="left")
    style_axis(axis)
    axis.grid(axis="y", visible=False)


def plot_threads(axis, results):
    """Courbes : temps moyen d'une epoch selon le nombre de threads, min-max sur les rounds."""
    subset = [row for row in results if row["dataset"] == "subset"]
    reference = mean(row["seconds"] for row in subset if row["variant"] == "avant")
    axis.axhline(reference, color=BASE_GREY, linestyle="--", linewidth=1.5)
    axis.text(2.3, reference + 0.12, f"avant le multithreading : {reference:.2f} s", va="bottom", color=MUTED, fontsize=9)

    for variant in ("o2", "native"):
        threads = sorted({row["threads"] for row in subset if row["variant"] == variant})
        runs = [[row["seconds"] for row in subset if row["variant"] == variant and row["threads"] == count] for count in threads]
        means = [mean(values) for values in runs]
        errors = [[m - min(v) for m, v in zip(means, runs)], [max(v) - m for m, v in zip(means, runs)]]
        axis.errorbar(threads, means, yerr=errors, color=COLORS[variant], linewidth=2, marker="o", markersize=8,
                      markeredgecolor="white", markeredgewidth=2, capsize=0, elinewidth=1.2, label=NAMES[variant])
        best = min(range(len(means)), key=means.__getitem__)
        axis.annotate(f"{means[best]:.2f} s  ×{reference / means[best]:.1f}", (threads[best], means[best]),
                      xytext=(8, 10) if variant == "o2" else (10, -14), textcoords="offset points", color=TEXT, fontsize=9)

    axis.set_xscale("log", base=2)
    axis.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    axis.set_xlim(0.8, 10)
    axis.set_ylim(0, reference * 1.25)
    axis.set_xlabel("nombre de threads (MYTORCH_THREADS)", color=MUTED, fontsize=9)
    axis.set_ylabel("secondes par epoch (moyenne, barre = min–max)", color=MUTED, fontsize=9)
    axis.set_title("Selon le nombre de threads (54 000 positions, 4 rounds)", color=TEXT, fontsize=11, loc="left")
    axis.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="lower left")
    style_axis(axis)


def plot(results):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    plot_full_epoch(axes[0], results)
    plot_threads(axes[1], results)
    fig.suptitle("Multithreading : temps d'entraînement d'une epoch (config finale 781-256-128-6, batch 64)",
                 color=TEXT, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=150, facecolor="white")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="store_true", help="refaire les mesures avant de tracer")
    parser.add_argument("--rounds", type=int, default=4, help="nombre de rounds sur le sous-ensemble")
    args = parser.parse_args()
    if args.run:
        run_benchmark(args.rounds)
    plot(load_results())
    print(f"graphique : {FIGURE}")


if __name__ == "__main__":
    main()
