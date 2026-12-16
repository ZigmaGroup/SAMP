#!/usr/bin/env python3
"""Draw the paper's Fig. 3 (complete_cost.pdf) and Fig. 4 (scalability_lines.pdf).

Every plotted value is read from the retained raw records; nothing is typed in:

* Fig. 3: the 50-round ``*_phase_timing.csv`` of each training job.  BatchCrypt
  comes from the 2026-12-15 supplemental rerun (serial, precomputed key);
  SAMP-Paillier, SAMP-BFV and PE-FedAvg come from the 2026-12-12
  rerun (the 2026-12-15 MNIST SAMP-Paillier control job confirms the latter is
  still representative; see ``--control-tolerance``).
* Fig. 4: ``fig4/<model>_n<n>/result.json`` of the 2026-12-15 rerun, runs 2-6
  (run 1 is the warm-up).  The upload curve is the slowest single client's
  upload timer (max over the n per-client timers, not a mean or sum) plus the
  server's homomorphic addition; the CSV also splits the two.

Cryptographic latency (Fig. 3) = max client encryption + server homomorphic
aggregation + decryption/combine + decoding (+ for SAMP the verification
segment: slowest client tag + slowest member offset sum + projection check).
It excludes local training, quantization and packing, NIZK proofs and network
transfer for every scheme.

The script also writes ``figure3_values.csv`` and ``figure4_values.csv`` with the
plotted numbers and, with ``--paper-dir``, checks that the numbers quoted in
Tab. 5, Sec. 6.3 and Sec. 6.4 of the manuscript (``body/Analysis.tex``) match the
data at the paper's rounding; any mismatch exits non-zero before a figure is
written.

Requires matplotlib 3.10 (the published PDFs used 3.10.9) and the Times New Roman
font; the manuscript uses IEEEtran's Times body font.

Usage:
  python scripts/plot_paper_figures.py \\
      --rerun-1212 <samp-paper-rerun-20261212>/results \\
      --rerun-1215 <samp-paper-supplemental-rerun-20261215>/results \\
      --paper-dir <manuscript source> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

DATASETS = (("mnist", "MNIST"), ("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100"))
# key, label, job suffix, CSV stem, source rerun
SCHEMES = (
    ("batchcrypt", "BatchCrypt", "batchcrypt", "BatchCrypt", "1215"),
    ("samp_paillier", "SAMP-Paillier", "samp_paillier", "SAMP", "1212"),
    ("pefedavg", "PE-FedAvg", "pefedavg", "CKKS", "1212"),
    ("samp_bfv", "SAMP-BFV", "samp_bfv", "T_BFV", "1212"),
)
SAMP_SCHEMES = ("samp_paillier", "samp_bfv")
# One colour (and hatch) per scheme, shared by both figures.
COLORS = {"batchcrypt": "#9b9da0", "samp_paillier": "#406483",
          "pefedavg": "#d7d8da", "samp_bfv": "#60968e"}
HATCHES = {"batchcrypt": "", "samp_paillier": "///", "pefedavg": "..", "samp_bfv": "\\\\\\"}
STAGES = (("encryption_s", "Encryption", "#2b2b2b"), ("aggregation_s", "Aggregation", "#7a7a7a"),
          ("decrypt_decode_s", "Decrypt/decode", "#bdbdbd"), ("verification_s", "Verification", "#e9e9e9"))
FIG4_MODELS = (("mnist", "MNIST"), ("cifar10", "CIFAR-10"))
FIG4_N = (4, 8, 16, 32, 64, 128, 256)
SEQUENTIAL_MAX_N = 64

FONT = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.55, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "hatch.linewidth": 0.45,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


class Mismatch(Exception):
    pass


def _mean(rows, key):
    values = [float(row[key]) for row in rows if row.get(key, "") not in ("", None)]
    return statistics.mean(values) if values else 0.0


def fig3_record(root: Path, dataset: str, scheme) -> dict:
    key, label, job, stem, source = scheme
    path = root / "fig3" / f"{dataset}_{job}_seed42" / "logs" / f"{stem}_phase_timing.csv"
    rows = list(csv.DictReader(path.open(newline="")))
    if len(rows) != 50:
        raise Mismatch(f"{path}: expected 50 rounds, found {len(rows)}")
    enc = _mean(rows, "client_encrypt_max_seconds")
    agg = _mean(rows, "server_homomorphic_aggregate_seconds")
    dec = _mean(rows, "partial_decrypt_seconds") + _mean(rows, "server_decrypt_or_combine_seconds")
    decode = _mean(rows, "decode_seconds")
    if key in SAMP_SCHEMES:
        ver = (_mean(rows, "client_tag_max_seconds") + _mean(rows, "member_offset_sum_max_seconds")
               + _mean(rows, "verification_seconds"))
        projections = {row["projections"] for row in rows}
        if projections != {"9"}:
            raise Mismatch(f"{path}: expected s = 9, found {sorted(projections)}")
    else:
        ver = 0.0
    return {
        "dataset": dataset, "scheme": key, "label": label, "source": source,
        "source_file": str(path.relative_to(root.parent)), "rounds": len(rows),
        "encryption_s": enc, "aggregation_s": agg, "decryption_s": dec, "decoding_s": decode,
        "decrypt_decode_s": dec + decode, "verification_s": ver,
        "agg_time_s": enc + agg, "total_s": enc + agg + dec + decode + ver,
        "packing_max_s": _mean(rows, "client_encode_max_seconds"),
        "uplink_mb": _mean(rows, "uplink_bytes") / 1e6,
    }


def fig4_record(root: Path, model: str, n: int) -> dict:
    path = root / "fig4" / f"{model}_n{n}" / "result.json"
    runs = json.loads(path.read_text("utf-8"))[0]["runs"]
    measured = [run for run in runs if run["run"] >= 2]
    if len(runs) != 6 or len(measured) != 5:
        raise Mismatch(f"{path}: expected 1 warm-up + 5 measured runs")
    for run in runs:
        parts = run["client_tag_max_ms"] + run["member_offset_sum_max_ms"] + run["verification_ms"]
        if abs(parts - run["verification_segment_ms"]) > 1e-6 or run["projections"] != 9:
            raise Mismatch(f"{path}: run {run['run']} segment or s mismatch")
    for run in runs:
        if abs(run["client_encryption_max_ms"] + run["homomorphic_aggregation_ms"] - run["enc_agg_ms"]) > 1e-6:
            raise Mismatch(f"{path}: run {run['run']} upload + aggregation mismatch")
    # Plotted: the slowest single client's upload timer (max over n clients) plus server addition.
    upload = [run["enc_agg_ms"] for run in measured]
    slowest = [run["client_encryption_max_ms"] for run in measured]
    addition = [run["homomorphic_aggregation_ms"] for run in measured]
    segment = [run["verification_segment_ms"] for run in measured]
    return {
        "dataset": model, "n": n, "t": runs[0]["t"], "d": runs[0]["dimension"],
        "execution": "sequential" if n <= SEQUENTIAL_MAX_N else "30 workers",
        "measured_runs": len(measured), "source_file": str(path.relative_to(root.parent)),
        "upload_agg_mean_ms": statistics.mean(upload), "upload_agg_sd_ms": statistics.stdev(upload),
        "slowest_upload_mean_ms": statistics.mean(slowest), "slowest_upload_sd_ms": statistics.stdev(slowest),
        "aggregation_mean_ms": statistics.mean(addition), "aggregation_sd_ms": statistics.stdev(addition),
        "verification_segment_mean_ms": statistics.mean(segment),
        "verification_segment_sd_ms": statistics.stdev(segment),
        "segment_share_percent": 100.0 * statistics.mean(segment) / statistics.mean(upload),
    }


def control_check(root_1212: Path, root_1215: Path, tolerance: float) -> dict:
    old = fig3_record(root_1212, "mnist", SCHEMES[1])
    new = fig3_record(root_1215, "mnist", SCHEMES[1])
    result = {}
    for field in ("agg_time_s", "total_s"):
        deviation = abs(new[field] / old[field] - 1.0) * 100.0
        result[field] = deviation
        if deviation > tolerance:
            raise Mismatch(f"control {field} deviates {deviation:.3f}% > {tolerance}%")
    return result


# --------------------------------------------------------------------------- text checks

def _f(value: float, digits: int) -> str:
    return f"{value:.{digits}f}"


def expected_quotes(f3: dict, f4: dict) -> list[tuple[str, str]]:
    """(description, exact LaTeX fragment) pairs derived from the data."""

    def r(ds, scheme):
        return f3[ds, scheme]

    bc_p_agg = [100 * (r(d, "samp_paillier")["agg_time_s"] / r(d, "batchcrypt")["agg_time_s"] - 1) for d, _ in DATASETS]
    bc_p_tot = [100 * (r(d, "samp_paillier")["total_s"] / r(d, "batchcrypt")["total_s"] - 1) for d, _ in DATASETS]
    segments = [1000 * r(d, s)["verification_s"] for d, _ in DATASETS for s in SAMP_SCHEMES]
    bfv_segments = [1000 * r(d, "samp_bfv")["verification_s"] for d, _ in DATASETS]
    seg_share = [100 * r(d, "samp_paillier")["verification_s"] / r(d, "samp_paillier")["total_s"] for d, _ in DATASETS]
    speedup = [r(d, "samp_paillier")["agg_time_s"] / r(d, "samp_bfv")["agg_time_s"] for d, _ in DATASETS]
    vs_pe = [100 * (1 - r(d, "samp_bfv")["agg_time_s"] / r(d, "pefedavg")["agg_time_s"]) for d, _ in DATASETS]
    packing = [1000 * r(d, "samp_paillier")["packing_max_s"] for d, _ in DATASETS]

    def triple(values, digits, unit=""):
        a, b, c = (_f(v, digits) for v in values)
        return f"${a}{unit}$, ${b}{unit}$, and ${c}{unit}$"

    quotes = [
        ("6.3 Agg. Time gap", triple(bc_p_agg, 2, r"\%") + " on MNIST, CIFAR-10, and CIFAR-100"),
        ("6.3 Agg. Time pairs", "(" + ", ".join(
            ("and " if i == 2 else "") + f"${_f(r(d, 'samp_paillier')['agg_time_s'], 2)}$ versus "
            f"${_f(r(d, 'batchcrypt')['agg_time_s'], 2)}$~s" for i, (d, _) in enumerate(DATASETS)) + ")"),
        ("6.3 Fig. 3 totals", triple([r(d, "samp_paillier")["total_s"] for d, _ in DATASETS], 2)
         + "~s versus " + triple([r(d, "batchcrypt")["total_s"] for d, _ in DATASETS], 2) + "~s for BatchCrypt"),
        ("6.3 Fig. 3 total gap", triple(bc_p_tot, 2, r"\%") + " more"),
        ("6.3 verification segment range",
         f"${_f(min(segments), 1)}" + r"\text{--}" + f"{_f(max(segments), 1)}$~ms per"),
        ("6.3 SAMP-BFV segment range",
         f"${_f(min(bfv_segments), 1)}" + r"\text{--}" + f"{_f(max(bfv_segments), 1)}$~ms for" + r" \name-BFV"),
        ("6.3 segment share", f"${_f(min(seg_share), 2)}\\%$ to ${_f(max(seg_share), 2)}\\%$"),
        ("6.3 quantization and packing", f"${min(packing):.0f}" + r"\text{--}" + f"{max(packing):.0f}$~ms"),
        ("6.3 SAMP-BFV Agg. Time", f"${_f(r('mnist', 'samp_bfv')['agg_time_s'], 2)}$~s on MNIST, "
         f"${_f(r('cifar10', 'samp_bfv')['agg_time_s'], 2)}$~s on CIFAR-10, and "
         f"${_f(r('cifar100', 'samp_bfv')['agg_time_s'], 2)}$~s on CIFAR-100"),
        ("6.3 BFV speedup", f"${_f(min(speedup), 1)}\\times$ to ${_f(max(speedup), 1)}\\times$"),
        ("6.3 BFV vs PE-FedAvg", f"${_f(min(vs_pe), 1)}\\%$ to ${_f(max(vs_pe), 1)}\\%$"),
        ("6.3 PE-FedAvg Agg. Time", "at $" + ", ".join(
            _f(r(d, "pefedavg")["agg_time_s"], 2) for d, _ in DATASETS[:2]) + ",$ and $"
         + _f(r("cifar100", "pefedavg")["agg_time_s"], 2) + "$~s"),
        ("6.3 SAMP-BFV round", triple([r(d, "samp_bfv")["total_s"] for d, _ in DATASETS], 2) + "~s on MNIST"),
    ]

    def seg_range(model):
        values = [f4[model, n]["verification_segment_mean_ms"] for n in FIG4_N if n <= SEQUENTIAL_MAX_N]
        return f"${_f(min(values), 1)}" + r"\text{--}" + f"{_f(max(values), 1)}$~ms"

    def share_range(records):
        values = [rec["segment_share_percent"] for rec in records]
        return f"{_f(min(values), 2)}" + r"\text{--}" + f"{_f(max(values), 2)}"

    def sec(model, n, field):
        return f"${_f(f4[model, n][field] / 1000, 1)}$~s"

    shares = [rec["segment_share_percent"] for rec in f4.values()]
    sequential = [rec for (m, n), rec in f4.items() if n <= SEQUENTIAL_MAX_N]
    parallel = [rec for (m, n), rec in f4.items() if n > SEQUENTIAL_MAX_N]
    big = FIG4_N[-1]
    quotes += [
        ("6.4 flat segment up to n=64",
         f"up to $n={SEQUENTIAL_MAX_N}$, at {seg_range('mnist')} on MNIST and {seg_range('cifar10')} on CIFAR-10"),
        ("6.4 segment at n=256",
         f"${_f(f4['mnist', big]['verification_segment_mean_ms'], 1)}$~ms and "
         f"${_f(f4['cifar10', big]['verification_segment_mean_ms'], 1)}$~ms at $n={big}$"),
        ("6.4 segment share", f"from ${_f(min(shares), 2)}\\%$ to ${_f(max(shares), 2)}\\%$"),
        ("6.4 share by regime", f"${share_range(sequential)}\\%$ for sequential runs and "
         f"${share_range(parallel)}\\%$ with workers"),
        ("6.4 MNIST upload + aggregation",
         f"from {sec('mnist', SEQUENTIAL_MAX_N, 'upload_agg_mean_ms')} at $n={SEQUENTIAL_MAX_N}$ to "
         f"{sec('mnist', big, 'upload_agg_mean_ms')} at $n={big}$ and its standard deviation from "
         f"${_f(f4['mnist', SEQUENTIAL_MAX_N]['upload_agg_sd_ms'] / 1000, 2)}$~s to "
         f"${_f(f4['mnist', big]['upload_agg_sd_ms'] / 1000, 2)}$~s"),
        ("6.4 MNIST decomposition",
         f"accounts for {sec('mnist', SEQUENTIAL_MAX_N, 'aggregation_mean_ms')} and "
         f"{sec('mnist', big, 'aggregation_mean_ms')} of these totals, and the slowest client upload for "
         f"{sec('mnist', SEQUENTIAL_MAX_N, 'slowest_upload_mean_ms')} and "
         f"{sec('mnist', big, 'slowest_upload_mean_ms')}"),
        ("6.4 n=8 versus Fig. 3", f"${_f(f4['mnist', 8]['verification_segment_mean_ms'], 1)}$~ms versus "
         f"${_f(1000 * r('mnist', 'samp_paillier')['verification_s'], 1)}$~ms"),
        ("6.4 MNIST d", "$d=" + f"{f4['mnist', 4]['d']:,}".replace(",", "{,}") + "$"),
        ("6.4 CIFAR-10 d", "$d=" + f"{f4['cifar10', 4]['d']:,}".replace(",", "{,}") + "$"),
    ]
    return quotes


def check_paper(paper_dir: Path, f3: dict, f4: dict) -> list[str]:
    text = (paper_dir / "body" / "Analysis.tex").read_text("utf-8")
    flat = re.sub(r"\s+", " ", text)
    problems = []
    for description, fragment in expected_quotes(f3, f4):
        if re.sub(r"\s+", " ", fragment) not in flat:
            problems.append(f"{description}: data gives {fragment!r}, not found in Analysis.tex")

    # Tab. 5 Agg. Time rows: FedAvg | BatchCrypt | SAMP-Paillier | PE-FedAvg | SAMP-BFV.
    rows = re.findall(r"& Agg\. Time \(s\) & ([0-9.]+) & ([0-9.]+) & ([0-9.]+) & ([0-9.]+) & ([0-9.]+) \\\\", text)
    if len(rows) != 3:
        problems.append(f"Tab. 5: expected 3 Agg. Time rows, found {len(rows)}")
    else:
        for (dataset, label), row in zip(DATASETS, rows):
            for scheme, quoted in zip(("batchcrypt", "samp_paillier", "pefedavg", "samp_bfv"), row[1:]):
                value = _f(f3[dataset, scheme]["agg_time_s"], 2)
                if value != quoted:
                    problems.append(f"Tab. 5 {label} {scheme}: data {value}, paper {quoted}")
    for symbol in ("$K=", "$1/K$"):
        if symbol in text:
            problems.append(f"notation: {symbol!r} in Analysis.tex; the experiments use $n$ for the client count")
    return problems


# --------------------------------------------------------------------------- drawing

def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#d8d8d8", linewidth=0.45, linestyle="--", zorder=0)
    ax.set_axisbelow(True)


def draw_fig3(f3: dict, path: Path):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(3.5, 3.65), gridspec_kw={"height_ratios": [1.0, 1.05]})
    fig.subplots_adjust(left=0.205, right=0.875, top=0.86, bottom=0.165, hspace=0.62)
    width = 0.19
    for j, (dataset, _) in enumerate(DATASETS):
        for k, (key, *_rest) in enumerate(SCHEMES):
            value = f3[dataset, key]["total_s"]
            x = j + (k - 1.5) * width
            top.bar(x, value, width=width * 0.92, color=COLORS[key], hatch=HATCHES[key],
                    edgecolor="#404040", linewidth=0.45, zorder=3)
            top.text(x, value * 1.18, f"{value:.2f}", ha="center", va="bottom", fontsize=5.6, rotation=90)
    top.set_yscale("log")
    top.set_ylim(0.1, 2000)
    top.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100, 1000]))
    top.set_yticklabels(["0.1", "1", "10", "100", "1000"])
    top.yaxis.set_minor_locator(NullLocator())
    top.set_xticks(range(3), [label for _, label in DATASETS])
    top.tick_params(axis="x", length=0)
    top.set_ylabel("Cryptographic\nlatency (s)")
    top.set_title("(a) Cryptographic latency", pad=4)
    _clean(top)
    fig.legend([Patch(facecolor=COLORS[k], hatch=HATCHES[k], edgecolor="#404040", linewidth=0.45)
                for k, *_ in SCHEMES], [s[1] for s in SCHEMES], loc="upper center",
               bbox_to_anchor=(0.55, 1.0), ncol=2, frameon=False, handlelength=1.4,
               columnspacing=1.2, handletextpad=0.4)

    labels, y = [], []
    for j, (dataset, dlabel) in enumerate(DATASETS):
        for k, scheme in enumerate(SAMP_SCHEMES):
            rec = f3[dataset, scheme]
            pos = -(j * 2.4 + k)
            y.append(pos)
            labels.append(f"{dlabel} {'P' if scheme == 'samp_paillier' else 'BFV'}")
            left = 0.0
            for field, _, color in STAGES:
                share = 100.0 * rec[field] / rec["total_s"]
                bottom.barh(pos, share, left=left, height=0.78, color=color, edgecolor="#404040",
                            linewidth=0.35, zorder=3)
                left += share
            bottom.text(101.5, pos, f"{1000 * rec['verification_s']:.1f} ms", va="center", fontsize=6.2)
    bottom.set_yticks(y, labels, fontsize=6.5)
    bottom.set_xlim(0, 100)
    bottom.set_xticks([0, 20, 40, 60, 80, 100])
    bottom.set_xlabel("Share of cryptographic latency (%)", labelpad=2)
    bottom.set_title("(b) SAMP stage shares (labels: verification segment)", pad=4)
    bottom.spines[["top", "right"]].set_visible(False)
    bottom.tick_params(axis="y", length=0)
    bottom.legend([Patch(facecolor=c, edgecolor="#404040", linewidth=0.35) for _, _, c in STAGES],
                  [name for _, name, _ in STAGES], loc="upper center", bbox_to_anchor=(0.42, -0.30),
                  ncol=4, frameon=False, handlelength=1.1, columnspacing=0.8, handletextpad=0.3)
    fig.savefig(path, metadata={"Title": "SAMP Fig. 3: cryptographic latency", "Author": "",
                                "CreationDate": None, "ModDate": None})
    plt.close(fig)


def draw_fig4(f4: dict, path: Path):
    color = COLORS["samp_paillier"]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.05), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.80, bottom=0.2, wspace=0.12)
    split = math.sqrt(SEQUENTIAL_MAX_N * FIG4_N[FIG4_N.index(SEQUENTIAL_MAX_N) + 1])
    for ax, (model, label), tag in zip(axes, FIG4_MODELS, "ab"):
        ns = list(FIG4_N)
        upload = [f4[model, n]["upload_agg_mean_ms"] for n in ns]
        upload_sd = [f4[model, n]["upload_agg_sd_ms"] for n in ns]
        seg = [f4[model, n]["verification_segment_mean_ms"] for n in ns]
        seg_sd = [f4[model, n]["verification_segment_sd_ms"] for n in ns]
        ax.errorbar(ns, upload, yerr=upload_sd, color=color, marker="o", markersize=3, linewidth=0.9,
                    linestyle="-", capsize=1.8, elinewidth=0.6, zorder=3)
        ax.errorbar(ns, seg, yerr=seg_sd, color=color, marker="s", markersize=3, linewidth=0.9,
                    linestyle="--", markerfacecolor="white", capsize=1.8, elinewidth=0.6, zorder=3)
        ax.axvline(split, color="#555555", linestyle=(0, (3, 2)), linewidth=0.7, zorder=2)
        ax.text(split / 1.08, 1.2e5, "sequential", ha="right", va="center", fontsize=6.2)
        ax.text(split * 1.3, 1.2e5, "30\nworkers", ha="left", va="center", fontsize=6.2,
                linespacing=0.95)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(5, 3e5)
        ax.set_xlim(3.3, 310)
        ax.set_xlabel("Clients $n$", labelpad=2)
        d_text = f"{f4[model, 4]['d']:,}".replace(",", "{,}")
        ax.set_title(f"({tag}) {label} ($d={d_text}$)", pad=3)
        _clean(ax)
    axes[0].set_ylabel("Latency (ms)")
    handles = [plt.Line2D([], [], color=color, marker="o", markersize=3, linewidth=0.9),
               plt.Line2D([], [], color=color, marker="s", markersize=3, linewidth=0.9, linestyle="--",
                          markerfacecolor="white")]
    fig.legend(handles, ["Slowest client upload + aggregation", "Verification segment"], loc="upper center",
               bbox_to_anchor=(0.55, 1.0), ncol=2, frameon=False, handlelength=2.0, columnspacing=0.9)
    fig.savefig(path, metadata={"Title": "SAMP Fig. 4: cohort scalability", "Author": "",
                                "CreationDate": None, "ModDate": None})
    plt.close(fig)


def write_csv(path: Path, records: list[dict]):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in record.items()})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rerun-1212", type=Path, required=True, help="results/ of the 2026-12-12 rerun")
    parser.add_argument("--rerun-1215", type=Path, required=True, help="results/ of the 2026-12-15 rerun")
    parser.add_argument("--paper-dir", type=Path, required=True, help="manuscript source (body/Analysis.tex)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--control-tolerance", type=float, default=2.0,
                        help="max %% deviation of the MNIST SAMP-Paillier control job (default 2)")
    args = parser.parse_args(argv)

    try:
        control = control_check(args.rerun_1212, args.rerun_1215, args.control_tolerance)
        roots = {"1212": args.rerun_1212, "1215": args.rerun_1215}
        f3 = {(d, s[0]): fig3_record(roots[s[4]], d, s) for d, _ in DATASETS for s in SCHEMES}
        f4 = {(m, n): fig4_record(args.rerun_1215, m, n) for m, _ in FIG4_MODELS for n in FIG4_N}
    except Mismatch as error:
        print(f"data check failed: {error}", file=sys.stderr)
        return 1
    problems = check_paper(args.paper_dir, f3, f4)
    if problems:
        print("manuscript does not match the data:", *problems, sep="\n  ", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.out_dir / "figure3_values.csv", list(f3.values()))
    write_csv(args.out_dir / "figure4_values.csv", list(f4.values()))
    plt.rcParams.update(FONT)
    draw_fig3(f3, args.out_dir / "complete_cost.pdf")
    draw_fig4(f4, args.out_dir / "scalability_lines.pdf")
    print(f"control deviation: Agg. Time {control['agg_time_s']:.4f}%, total {control['total_s']:.4f}%")
    print(f"{len(expected_quotes(f3, f4)) + 12} manuscript values match; wrote figures and CSVs to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
