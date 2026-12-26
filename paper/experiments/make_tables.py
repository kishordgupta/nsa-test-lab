"""Writes the tables and the numbers quoted in the paper to ../generated.

Reads the files in results/. Run it after the experiments:

    nsa-benchmark --seeds 0,1,2         -> copy reports/results.csv to results/synthetic.csv
    python benchmark_collections.py PYOD_DIR ADBENCH_DIR   -> results/collections/*.csv
    python benchmark_tuned.py PYOD_DIR ADBENCH_DIR --configs 20   -> results/tuned/*.csv
    python benchmark_cold_start.py PYOD_DIR ADBENCH_DIR    -> results/cold_start/*.csv
    python cross_language.py && node cross_language.mjs
    python chaotic_check.py && node chaotic_check.mjs
    node false_alarms.mjs
    python custom_detector.py
    python make_tables.py
"""

import csv
import inspect
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import nsa_test_lab
from nsa_test_lab import VDetector, model_info, model_names

HERE = Path(__file__).parent
RESULTS = HERE / "results"
OUT = HERE.parent / "generated"
JS_RELEASE = "0.1.2"  # Current release of the JavaScript package.
# Classes that version 2.0.0 of the Python package rewrote to follow their
# papers. The JavaScript package still has their earlier form, so the two
# experiments that involve it (agreement and speed, false alarms) leave them out.
REWRITTEN = {"AINSA", "ANSA", "AntigenNSA", "MatrixNSA", "MNSA", "NSSAC", "ODNSA",
             "OALIDetector"}

# family -> (class, citation key, fidelity, extras). C: core mechanism,
# I: interpretation. y: uses labels, o: online. A dagger marks a class whose
# source we only know through the review.
CATALOGUE = {
    "Binary": [("BinaryNSA", "forrest1994self", "C", ""),
               ("RChunkNSA", "balthrop2002coverage", "C", "")],
    "Real-valued": [("RNSA", "gonzalez2003anomaly", "C", ""),
                    ("RRNSA", "gonzalez2003randomized", "C", ""),
                    ("MatrixNSA", "yi2008matrix", "C", "")],
    "Variable radius": [("VDetector", "ji2009vdetector", "C", ""),
                        ("BoundaryVDetector", "gupta2022negative", "I", "d"),
                        ("IVRNSA", "gupta2022negative", "I", "d"),
                        ("BIORVNSA", "cui2015biorv", "I", ""),
                        ("RENNSA", "ren2021novel", "I", "")],
    "Grid": [("GridNSA", "gupta2022negative", "C", ""),
             ("GFRNSA", "chen2014gfrnsa", "I", ""),
             ("GBRNSA", "zhang2013gbrnsa", "C", ""),
             ("NSSAC", "fakhari2011nssac", "C", "y")],
    "Boundary": [("FBNSA", "li2015fbnsa", "C", ""),
                 ("VORNSA", "zhu2017vornsa", "C", "")],
    "Adaptive": [("ANSA", "zeng2009ansa", "C", "yo"),
                 ("AINSA", "deng2020ainsa", "C", "y")],
    "Robust": [("ORNSA", "li2010ornsa", "C", ""),
               ("FtNSA", "gong2012ftnsa", "C", "")],
    "Clustering": [("CBNSA", "chen2013cbnsa", "C", ""),
                   ("HCRNSA", "chen2011hcrnsa", "C", ""),
                   ("PRR2NSA", "zheng2013prr2", "C", ""),
                   ("CNSA", "chikh2019cnsa", "I", "")],
    "Density": [("DENSA", "fouladvand2017densa", "I", ""),
                ("AntigenNSA", "yang2017antigen", "C", "")],
    "Optimisation": [("OptimizedNSA", "xu2011optimization", "C", ""),
                     ("EvoSeedRNSA", "zhang2014evoseed", "C", ""),
                     ("NSADE", "idris2014de", "I", ""),
                     ("NSAPSO", "idris2014pso", "I", ""),
                     ("GANSA", "gao2006genetic", "I", ""),
                     ("ClonalNSA", "gao2006clonal", "I", ""),
                     ("IORNSA", "xiao2015iornsa", "I", ""),
                     ("ODNSA", "selahshoor2019odnsa", "C", ""),
                     ("ChaoticNSA", "aydin2010chaotic", "I", "")],
    "Hybrid": [("HNSAIDSA", "chikh2014hnsaidsa", "I", "y"),
               ("NSAII", "gupta2022negative", "I", "y"),
               ("NSNAD", "belhadj2020nsnad", "I", "y")],
    "Online": [("OALFBNSA", "li2016oalfb", "I", "yo"),
               ("OALIDetector", "li2015oali", "C", "o")],
    "Ensemble": [("MNSA", "pamukov2017mnsa", "C", "")],
    "Shape": [("MultiShapeNSA", "balachandran2007multishape", "I", ""),
              ("FuzzyNSA", "gomez2003fuzzy", "I", "")],
}
BASELINES = {"1-NN": "1-NN", "LOF": "Local outlier factor",
             "IsolationForest": "Isolation forest",
             "OneClassSVM": "One-class SVM"}


def read(name):
    with (RESULTS / name).open() as handle:
        return list(csv.DictReader(handle))


def thousands(value):
    return f"{value:,}".replace(",", "{,}")


def scientific(value):
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def tuned_results(numbers, datasets, detectors, methods, n_splits, data, runs, groups, **_):
    """Numbers of the random search; returns the tuned mean AUC of every method."""
    search = defaultdict(dict)  # (model, dataset, seed) -> {configuration: (AUC, half 1, half 2)}
    n_search, n_stopped = 0, 0
    tuned_files = sorted((RESULTS / "tuned").glob("*.csv"))
    assert len(tuned_files) == len(datasets) * n_splits, len(tuned_files)
    for path in tuned_files:
        with path.open() as handle:
            for row in csv.DictReader(handle):
                configs = search[row["model"], row["dataset"], row["seed"]]
                n_search += row["status"] != "skipped"
                n_stopped += row["status"] == "too long"
                if row["status"] == "ok":
                    configs[int(row["config"])] = tuple(
                        float(row[column]) for column in ("roc_auc", "roc_auc_half1", "roc_auc_half2"))
    # Configuration 0 is the default: it must repeat the benchmark above.
    for (name, d, seed), configs in search.items():
        if 0 in configs and runs[name, d][seed] is not None:
            assert abs(configs[0][0] - runs[name, d][seed]) < 1e-6, (name, d, seed)

    def select(configs):
        """AUC on each half of the configuration that is best on the other half.

        Ties go to the lower index, so that the default wins a tie.
        """
        keys = sorted(configs)
        first = max(keys, key=lambda k: configs[k][1])
        second = max(keys, key=lambda k: configs[k][2])
        return (configs[first][2] + configs[second][1]) / 2, (first, second)

    tuned, untuned, chosen = {}, {}, defaultdict(list)
    for name in methods:
        for d in datasets:
            splits = [search[name, d, str(seed)] for seed in range(n_splits)]
            if all(splits):
                picks = [select(configs) for configs in splits]
                tuned[name, d] = float(np.mean([auc for auc, _ in picks]))
                chosen[name] += [index for _, pair in picks for index in pair]
            if all(0 in configs for configs in splits):
                # The default configuration, scored on the two halves as well.
                untuned[name, d] = float(np.mean(
                    [(configs[0][1] + configs[0][2]) / 2 for configs in splits]))

    def tuned_average(name, table=None, group=None):
        table = tuned if table is None else table
        values = [table[name, d] for d in group or datasets if (name, d) in table]
        return float(np.mean(values)) if values else float("nan")

    def tuned_beats(name, other):
        done = [d for d in datasets if (name, d) in tuned]
        return tuned_average(name, group=done) > tuned_average(other, group=done)

    def gain(name):
        both = [d for d in datasets if (name, d) in tuned and (name, d) in untuned]
        return float(np.mean([tuned[name, d] - untuned[name, d] for d in both]))

    tuned_overall = {name: tuned_average(name) for name in methods}
    tuned_partial = {name for name in detectors
                     if any((name, d) not in tuned for d in datasets)}
    tuned_wins = {name: sum(tuned[name, d] > tuned["1-NN", d] for d in datasets
                            if (name, d) in tuned) for name in methods}
    tuned_ranked = sorted((name for name in detectors if name not in tuned_partial),
                          key=lambda name: -tuned_overall[name])
    gains = {name: gain(name) for name in methods}
    table = json.loads((RESULTS / "tuned_configurations.json").read_text())

    def share(parameter, test, offered=False):
        """Share of the selections whose `parameter` passes `test`, in percent.

        With `offered`, the share among the configurations of the search: what a
        selection at random would give.
        """
        picks = [config[parameter] for name in detectors if parameter in table[name][0]
                 for config in (table[name] if offered
                                else [table[name][index] for index in chosen[name]])]
        return f"{100 * np.mean([test(value) for value in picks]):.0f}"

    assert all((name, d) in tuned for name in BASELINES for d in datasets)
    # Statements of the paper that are made in words.
    assert tuned_ranked[:3] == ["FtNSA", "HNSAIDSA", "OALIDetector"]
    assert f"{tuned_overall['HNSAIDSA']:.3f}" == f"{tuned_overall['OALIDetector']:.3f}"
    assert not any(tuned_beats(name, "1-NN") for name in detectors)
    assert max(detectors, key=tuned_wins.get) == "FtNSA"
    numbers.update(
        tunedConfigs=max(len(configs) for configs in table.values()),
        tunedRandom=max(len(configs) for configs in table.values()) - 1,
        tunedFits=thousands(n_search), tunedStopped=thousands(n_stopped),
        tunedNN=f"{tuned_overall['1-NN']:.3f}", tunedLOF=f"{tuned_overall['LOF']:.3f}",
        tunedIF=f"{tuned_overall['IsolationForest']:.3f}",
        tunedSVM=f"{tuned_overall['OneClassSVM']:.3f}",
        tunedGainNN=f"{gains['1-NN']:.3f}", tunedGainLOF=f"{gains['LOF']:.3f}",
        tunedGainIF=f"{gains['IsolationForest']:.3f}", tunedGainSVM=f"{gains['OneClassSVM']:.3f}",
        tunedBest=tuned_ranked[0], tunedBestAUC=f"{tuned_overall[tuned_ranked[0]]:.3f}",
        tunedSecond=tuned_ranked[1], tunedSecondAUC=f"{tuned_overall[tuned_ranked[1]]:.3f}",
        tunedThird=tuned_ranked[2], tunedThirdAUC=f"{tuned_overall[tuned_ranked[2]]:.3f}",
        tunedAboveNN=sum(tuned_beats(name, "1-NN") for name in detectors),
        tunedAboveLOF=sum(tuned_beats(name, "LOF") for name in detectors),
        tunedAboveIF=sum(tuned_beats(name, "IsolationForest") for name in detectors),
        tunedAboveSVM=sum(tuned_beats(name, "OneClassSVM") for name in detectors),
        tunedMedian=f"{np.median([tuned_overall[name] for name in detectors]):.3f}",
        tunedGainMedian=f"{np.median([gains[name] for name in detectors]):.3f}",
        tunedGainMin=f"{min(gains[name] for name in detectors):.3f}",
        tunedGainMax=f"{max(gains[name] for name in detectors):.3f}",
        tunedGainMaxName=max(detectors, key=gains.get),
        tunedVD=f"{tuned_overall['VDetector']:.3f}", tunedGainVD=f"{gains['VDetector']:.3f}",
        tunedGainOALI=f"{gains['OALIDetector']:.3f}",
        tunedWinsVD=tuned_wins["VDetector"],
        tunedWinsMax=max(tuned_wins[name] for name in detectors),
        tunedWinsMaxName=max(detectors, key=tuned_wins.get),
        tunedSomeWin=sum(
            max(tuned[name, d] for name in detectors
                if name != "OALIDetector" and (name, d) in tuned)
            > max(tuned[name, d] for name in BASELINES) for d in datasets),
        tunedPartial=len(tuned_partial),
        tunedMarginShare=share("sampling_margin", lambda value: value < 0.5),
        tunedMarginOffered=share("sampling_margin", lambda value: value < 0.5, True),
        tunedMoreShare=share("n_detectors", lambda value: value > 128),
        tunedMoreOffered=share("n_detectors", lambda value: value > 128, True),
        tunedFewerOffered=share("n_detectors", lambda value: value < 128, True),
        tunedSmallSelfOffered=share("self_radius", lambda value: value < 1, True),
        tunedLargeSelfOffered=share("self_radius", lambda value: value > 1, True),
        tunedDefaultOffered=f"{100 / max(len(configs) for configs in table.values()):.0f}",
        tunedBestMargin=f"{tuned_overall[tuned_ranked[0]] - tuned_overall['1-NN']:.4f}",
        tunedMedianGap=f"{tuned_overall['1-NN'] - np.median([tuned_overall[name] for name in detectors]):.3f}",
        tunedWinsBest=tuned_wins[tuned_ranked[0]],
        tunedFewerShare=share("n_detectors", lambda value: value < 128),
        tunedSmallSelfShare=share("self_radius", lambda value: value < 1),
        tunedLargeSelfShare=share("self_radius", lambda value: value > 1),
        tunedDefaultShare=f"{100 * np.mean([index == 0 for name in detectors for index in chosen[name]]):.0f}",
        # The default configuration scored on the halves, to compare with realNN etc.
        halfNN=f"{tuned_average('1-NN', untuned):.3f}",
        halfMedian=f"{np.median([tuned_average(name, untuned) for name in detectors]):.3f}")
    for letter, (_, group) in zip("ABC", groups):
        numbers[f"tunedNN{letter}"] = f"{tuned_average('1-NN', group=group):.3f}"
        numbers[f"tunedVD{letter}"] = f"{tuned_average('VDetector', group=group):.3f}"
        numbers[f"tunedAboveNN{letter}"] = sum(
            tuned_average(name, group=[d for d in group if (name, d) in tuned])
            > tuned_average("1-NN", group=[d for d in group if (name, d) in tuned])
            for name in detectors)

    with (RESULTS / "tuned_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "features", *methods])
        for d in datasets:
            writer.writerow([d, data[d]["features"], *(
                f"{tuned[name, d]:.4f}" if (name, d) in tuned else "" for name in methods)])
    return {"overall": tuned_overall, "wins": tuned_wins, "partial": tuned_partial,
            "gains": gains, "tuned": tuned}


def cold_start_results(numbers, datasets, detectors, methods, n_splits, mean, **_):
    """Numbers of the cold-start experiment: a few normal rows for training."""
    cold = defaultdict(dict)  # (features, size, model, dataset) -> {seed: AUC or None}
    precision = defaultdict(dict)  # the same for the average precision
    cold_files = sorted((RESULTS / "cold_start").glob("*.csv"))
    assert len(cold_files) == len(datasets) * n_splits, len(cold_files)
    n_cold, n_slow, smallest = 0, 0, {}
    for path in cold_files:
        with path.open() as handle:
            for row in csv.DictReader(handle):
                n_cold += 1
                key = row["features"], row["size"], row["model"], row["dataset"]
                ok = row["status"] == "ok"
                assert ok or row["status"] == "too long", row
                n_slow += not ok
                cold[key][row["seed"]] = float(row["roc_auc"]) if ok else None
                precision[key][row["seed"]] = float(row["average_precision"]) if ok else None
                if row["size"] == "100":
                    smallest[row["dataset"]] = int(row["n_train"])
    sizes = ("10", "25", "50", "100", "all")
    cold_methods = (*BASELINES, "KDE", *detectors)
    cold_mean = {key: float(np.mean(list(values.values()))) for key, values in cold.items()
                 if None not in values.values()}
    # With all training rows and the original features, the benchmark above applies.
    for name in methods:
        for d in datasets:
            if (name, d) in mean:
                cold_mean["native", "all", name, d] = mean[name, d]

    def cold_average(features, size, name, group=None):
        values = [cold_mean[features, size, name, d] for d in group or datasets
                  if (features, size, name, d) in cold_mean]
        return float(np.mean(values)) if values else float("nan")

    def cold_above(features, size, other):
        """Detectors with a higher mean AUC than `other` where they finished."""
        count = 0
        for name in detectors:
            done = [d for d in datasets if (features, size, name, d) in cold_mean]
            count += (cold_average(features, size, name, done)
                      > cold_average(features, size, other, done))
        return count

    with (RESULTS / "cold_start_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["features", "size", "model", "mean_roc_auc", "data_sets"])
        for features in ("native", "pca2"):
            for size in sizes:
                for name in cold_methods:
                    done = sum((features, size, name, d) in cold_mean for d in datasets)
                    writer.writerow([features, size, name,
                                     f"{cold_average(features, size, name):.4f}", done])
    letters = dict(zip(sizes, "ABCDE"))
    for features, prefix in (("native", "coldN"), ("pca2", "coldP")):
        for size in sizes:
            tag = prefix + letters[size]
            values = {name: cold_average(features, size, name) for name in cold_methods}
            best = max(detectors, key=values.get)
            numbers.update({
                tag + "NN": f"{values['1-NN']:.3f}", tag + "IF": f"{values['IsolationForest']:.3f}",
                tag + "LOF": f"{values['LOF']:.3f}", tag + "SVM": f"{values['OneClassSVM']:.3f}",
                tag + "KDE": f"{values['KDE']:.3f}",
                tag + "Median": f"{np.median([values[name] for name in detectors]):.3f}",
                tag + "Best": best, tag + "BestAUC": f"{values[best]:.3f}",
                tag + "VD": f"{values['VDetector']:.3f}",
                tag + "AboveNN": cold_above(features, size, "1-NN"),
                tag + "AboveIF": cold_above(features, size, "IsolationForest"),
                tag + "AboveLOF": cold_above(features, size, "LOF"),
                tag + "AboveSVM": cold_above(features, size, "OneClassSVM"),
                tag + "AboveKDE": cold_above(features, size, "KDE"),
            })
    # The counterpart of the dual detector of the earlier study.
    def rank(features, size, name="PRR2NSA"):
        values = {other: cold_average(features, size, other) for other in cold_methods}
        return 1 + sum(value > values[name] for value in values.values())

    def wins(features, size, name, other):
        return sum(cold_mean[features, size, name, d] > cold_mean[features, size, other, d]
                   for d in datasets)

    # Average precision: how many detectors are above a baseline (not for "all" in
    # the original features, where the benchmark above recorded the AUC only).
    ap_mean = {key: float(np.mean(list(values.values()))) for key, values in precision.items()
               if None not in values.values()}

    def ap_above(features, size, other):
        def average(name, group):
            return float(np.mean([ap_mean[features, size, name, d] for d in group]))
        count = 0
        for name in detectors:
            done = [d for d in datasets if (features, size, name, d) in ap_mean]
            count += average(name, done) > average(other, done)
        return count

    numbers.update(
        coldFits=thousands(n_cold), coldSlow=n_slow, coldMethods=len(cold_methods),
        coldShort=sum(rows < 100 for rows in smallest.values()),
        coldShortMin=min(smallest.values()),
        coldNAPRR=f"{cold_average('native', '10', 'PRR2NSA'):.3f}",
        coldNCPRR=f"{cold_average('native', '50', 'PRR2NSA'):.3f}",
        coldNEPRR=f"{cold_average('native', 'all', 'PRR2NSA'):.3f}",
        coldPBPRR=f"{cold_average('pca2', '25', 'PRR2NSA'):.3f}",
        coldPEPRR=f"{cold_average('pca2', 'all', 'PRR2NSA'):.3f}",
        coldNAPRRRank=rank("native", "10"), coldNEPRRRank=rank("native", "all"),
        coldPBPRRRank=rank("pca2", "25"), coldPCPRRRank=rank("pca2", "50"),
        coldPEPRRRank=rank("pca2", "all"),
        coldPBPRRWins=wins("pca2", "25", "PRR2NSA", "1-NN"),
        coldPAMargin=f"{max(cold_average('pca2', '10', name) for name in detectors) - cold_average('pca2', '10', '1-NN'):.3f}",
        coldPCPRRWins=wins("pca2", "50", "PRR2NSA", "1-NN"),
        coldNAPRRWins=wins("native", "10", "PRR2NSA", "1-NN"),
        coldAPNAAboveLOF=ap_above("native", "10", "LOF"),
        coldAPNAAboveIF=ap_above("native", "10", "IsolationForest"),
        coldAPNAAboveNN=ap_above("native", "10", "1-NN"),
        coldAPPAAboveLOF=ap_above("pca2", "10", "LOF"),
        coldAPPAAboveIF=ap_above("pca2", "10", "IsolationForest"),
        coldAPPAAboveNN=ap_above("pca2", "10", "1-NN"),
        coldAPPAAboveKDE=ap_above("pca2", "10", "KDE"))

    # Statements of the cold-start section that the text makes in words.
    for size in sizes:
        values = {name: cold_average("native", size, name) for name in cold_methods}
        assert max(values, key=values.get) == "1-NN", size
    assert rank("native", "10") == 2 and rank("pca2", "25") == 1
    assert cold_above("pca2", "all", "1-NN") == 0
    assert ap_above("native", "10", "IsolationForest") == len(detectors)

    # The table of the cold-start section.
    labels = {**BASELINES, "KDE": "Kernel density", "PRR2NSA": r"\code{PRR2NSA}"}
    lines = [
        r"\begin{table}[t]",
        r"\caption{Cold start: mean AUC on the " + str(len(datasets)) + r" data sets by "
        r"number of normal training rows (default parameters). Best and median: of "
        r"the " + str(len(detectors)) + r" detectors; the best one differs by column.}",
        r"\label{tab:cold}",
        r"\footnotesize\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"Training rows & " + " & ".join(sizes) + r" \\",
    ]
    for features, title in (("native", "Original features"),
                            ("pca2", "Two principal components")):
        lines += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{title}}}}} \\"]
        table = {name: [cold_average(features, size, name) for size in sizes]
                 for name in cold_methods}
        best = [max(table[name][i] for name in cold_methods) for i in range(len(sizes))]

        def row(label, values, best=best):
            cells = [rf"\textbf{{{value:.3f}}}" if f"{value:.3f}" == f"{top:.3f}"
                     else f"{value:.3f}" for value, top in zip(values, best)]
            return label + " & " + " & ".join(cells) + r" \\"

        lines += [row(label, table[name]) for name, label in labels.items()]
        lines.append(row("Best detector", [max(table[name][i] for name in detectors)
                                           for i in range(len(sizes))]))
        lines.append(row("Median detector", [float(np.median([table[name][i] for name in detectors]))
                                             for i in range(len(sizes))]))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "cold.tex").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(exist_ok=True)
    classes = [row for rows in CATALOGUE.values() for row in rows]
    assert sorted(name for name, *_ in classes) == sorted(model_names())
    for name, _, fidelity, extras in classes:
        info = model_info(name)
        assert fidelity == info.fidelity[0].upper(), name
        assert ("y" in extras, "o" in extras) == (info.semi_supervised, info.online), name
    numbers = {
        "nModels": len(classes),
        "nFamilies": len(CATALOGUE),
        "nCore": sum(fidelity == "C" for _, _, fidelity, _ in classes),
        "nInterp": sum(fidelity == "I" for _, _, fidelity, _ in classes),
        "pyVersion": nsa_test_lab.__version__,
        "vdLines": len(inspect.getsource(inspect.getmodule(VDetector)).splitlines()),
    }

    # -- synthetic benchmark -------------------------------------------------
    synthetic = defaultdict(list)
    rows = read("synthetic.csv")
    for row in rows:
        assert not row["error"], row
        synthetic[row["model"]].append(float(row["roc_auc"]))
    synthetic = {name: float(np.mean(values)) for name, values in synthetic.items()}
    nn, forest = synthetic["1-NN (baseline)"], synthetic["IsolationForest (baseline)"]
    numbers.update(
        synDatasets=len({row["dataset"] for row in rows}),
        synRuns=thousands(len(rows)),
        synNN=f"{nn:.3f}", synIF=f"{forest:.3f}",
        synAboveNN=sum(synthetic[name] > nn for name, *_ in classes),
        synAboveIF=sum(synthetic[name] > forest for name, *_ in classes))

    # -- real data: the collections of PyOD and ADBench ----------------------------
    runs = defaultdict(dict)          # (model, dataset) -> {seed: AUC, or None if no score}
    data = {}
    problems = defaultdict(set)       # model -> data sets with a fit that gave no score
    n_fits = 0
    for path in sorted((RESULTS / "collections").glob("*.csv")):
        with path.open() as handle:
            for row in csv.DictReader(handle):
                n_fits += 1
                data[row["dataset"]] = {
                    "collection": row["collection"], "rows": int(row["n_rows"]),
                    "anomalies": int(row["n_anomalies"]), "features": int(row["n_features"])}
                ok = row["status"] == "ok"
                runs[row["model"], row["dataset"]][row["seed"]] = float(row["roc_auc"]) if ok else None
                if not ok:
                    problems[row["model"]].add(row["dataset"])
    datasets = sorted(data, key=lambda d: (data[d]["features"], d.lower()))
    detectors = [name for name, *_ in classes]
    seeds = {len(values) for values in runs.values()}
    assert len(seeds) == 1, "every data set needs the same number of splits"
    n_splits = next(iter(seeds))
    # A method has a result on a data set only if every split gave a score.
    mean = {key: float(np.mean(list(values.values()))) for key, values in runs.items()
            if None not in values.values()}

    def average(name, group):
        """Mean AUC over the data sets of `group` on which `name` finished."""
        values = [mean[name, d] for d in group if (name, d) in mean]
        return float(np.mean(values)) if values else float("nan")

    def beats(name, other, group):
        """Is `name` better than `other` on the data sets where it finished?"""
        done = [d for d in group if (name, d) in mean]
        return average(name, done) > average(other, done)

    overall = {name: average(name, datasets) for name in (*BASELINES, *detectors)}
    complete = [name for name in detectors if not problems[name]]
    ranked = sorted(complete, key=lambda name: -overall[name])
    wins = {name: sum(mean[name, d] > mean["1-NN", d] for d in datasets if (name, d) in mean)
            for name in (*BASELINES, *detectors)}
    groups = [(label, [d for d in datasets if low <= data[d]["features"] <= high])
              for label, low, high in (("2--10", 0, 10), ("11--50", 11, 50), ("51+", 51, 10**9))]
    slow = sorted((name for name in detectors if problems[name]),
                  key=lambda name: -len(problems[name]))
    assert not any(problems[name] for name in BASELINES)
    numbers.update(
        realDatasets=len(datasets),
        realPyod=sum(v["collection"] == "PyOD" for v in data.values()),
        realAdbench=sum(v["collection"] == "ADBench" for v in data.values()),
        realSplits=seeds.pop(), realFits=thousands(n_fits),
        realMinFeatures=min(v["features"] for v in data.values()),
        realMaxFeatures=thousands(max(v["features"] for v in data.values())),
        realBest=ranked[0], realBestAUC=f"{overall[ranked[0]]:.3f}",
        realSecond=ranked[1], realSecondAUC=f"{overall[ranked[1]]:.3f}",
        realNN=f"{overall['1-NN']:.3f}", realIF=f"{overall['IsolationForest']:.3f}",
        realLOF=f"{overall['LOF']:.3f}", realSVM=f"{overall['OneClassSVM']:.3f}",
        realAboveNN=sum(beats(name, "1-NN", datasets) for name in detectors),
        realAboveIF=sum(beats(name, "IsolationForest", datasets) for name in detectors),
        realAboveSVM=sum(beats(name, "OneClassSVM", datasets) for name in detectors),
        realMedian=f"{np.median([overall[name] for name in detectors]):.3f}",
        realMedianGap=f"{overall['1-NN'] - np.median([overall[name] for name in detectors]):.3f}",
        realVD=f"{overall['VDetector']:.3f}",
        realIncomplete=len(slow),
        realIncompleteNames=", ".join(rf"\code{{{name}}} ({len(problems[name])})" for name in slow))
    for letter, (_, group) in zip("ABC", groups):
        numbers[f"realGroup{letter}"] = len(group)
        numbers[f"realVD{letter}"] = f"{average('VDetector', group):.3f}"
        numbers[f"realNN{letter}"] = f"{average('1-NN', group):.3f}"
        numbers[f"realAboveNN{letter}"] = sum(beats(name, "1-NN", group) for name in detectors)
        numbers[f"realAboveIF{letter}"] = sum(beats(name, "IsolationForest", group) for name in detectors)
    others = [name for name in detectors if name != "OALIDetector"]
    assert sorted(detectors, key=wins.get)[-2:] == ["RChunkNSA", "OALIDetector"]
    assert ranked[0] == "OALIDetector"
    numbers.update(
        # OALIDetector against 1-NN, data set by data set.
        realOALISame=sum(runs["OALIDetector", d] == runs["1-NN", d] for d in datasets),
        realWinsOALI=wins["OALIDetector"],
        realLossOALI=sum(mean["OALIDetector", d] < mean["1-NN", d] for d in datasets),
        realNSSAC=f"{overall['NSSAC']:.3f}",
        realSomeWin=sum(
            max(mean[name, d] for name in others if (name, d) in mean)
            > max(mean[name, d] for name in BASELINES) for d in datasets),
        realWinsRChunk=wins["RChunkNSA"], realRChunk=f"{overall['RChunkNSA']:.3f}",
        realWinsVD=wins["VDetector"], realNSAII=f"{overall['NSAII']:.3f}",
        realIFC=f"{average('IsolationForest', groups[2][1]):.3f}",
        realTooLong=sum(None in values.values() for values in runs.values()))
    population = [overall[name] for name in ("GANSA", "NSADE", "NSAPSO", "ClonalNSA")]
    numbers.update(popMin=f"{min(population):.3f}", popMax=f"{max(population):.3f}",
                   popAboveVD=sum(value > overall["VDetector"] for value in population))

    methods = (*BASELINES, *detectors)
    context = dict(numbers=numbers, datasets=datasets, detectors=detectors, methods=methods,
                   n_splits=n_splits, data=data, runs=runs, mean=mean, groups=groups)
    tuning = tuned_results(**context)
    cold_start_results(**context)

    # Mean AUC of every method on every data set, for the supplementary material.
    with (RESULTS / "collections_summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "collection", "rows", "anomalies", "features",
                         *BASELINES, *detectors])
        for d in datasets:
            writer.writerow([d, *data[d].values(), *(
                f"{mean[name, d]:.4f}" if (name, d) in mean else ""
                for name in (*BASELINES, *detectors))])

    # The table shows the best detectors, the V-detector and the best
    # population-based variant.
    # A detector with the same scores as one already shown is left out.
    def same(a, b):
        return all(runs[a, d] == runs[b, d] for d in datasets)

    shown = []
    for name in ranked:
        if len(shown) < 6 and not any(same(name, other) for other in shown):
            shown.append(name)
    for name in ("VDetector", max(("GANSA", "NSADE", "NSAPSO", "ClonalNSA"), key=overall.get)):
        if name not in shown:
            shown.append(name)
    # ... and the detectors that are best after tuning.
    best_tuned = [name for name in sorted(detectors, key=lambda name: -tuning["overall"][name])
                  if name not in tuning["partial"]]
    for name in best_tuned[:3]:
        if not any(same(name, other) for other in shown):
            shown.append(name)
    shown.sort(key=lambda name: -overall[name])
    # Classes that coincide in a batch fit without labels (Section 3 of the paper).
    twins = {(a, b) for i, a in enumerate(detectors) for b in detectors[i + 1:] if same(a, b)}
    assert twins == {("VDetector", "IVRNSA"), ("VDetector", "ANSA"), ("IVRNSA", "ANSA"),
                     ("FtNSA", "HNSAIDSA")}, twins
    numbers.update(realDistinct=len(detectors) - 3)

    def cells(name):
        mark = r"\rlap{\textsuperscript{$\ast$}}" if problems[name] else ""
        out = [f"{average(name, group):.3f}" for _, group in groups]
        won = "--" if name == "1-NN" else str(wins[name])
        text = " & ".join(out) + rf" & {overall[name]:.3f}{mark} & {won}"
        mark = r"\rlap{\textsuperscript{$\ast$}}" if name in tuning["partial"] else ""
        return text + rf" & {tuning['overall'][name]:.3f}{mark}"

    lines = [
        r"\begin{table}[t]",
        r"\caption{Mean AUC on the " + str(len(datasets)) + r" data sets of PyOD and "
        r"ADBench, by number of features (" + str(numbers["realSplits"]) + r" splits "
        r"each). Wins: data sets with a higher AUC than 1-NN. Four baselines, the "
        r"best detectors, the V-detector, the best population-based variant, and the "
        r"median of all " + str(len(detectors)) + r" detectors. "
        r"Tuned: all data sets after the random search. "
        + (r"$\ast$: mean over the data sets on which the detector finished. "
           if any(problems[name] or name in tuning["partial"] for name in shown) else "")
        + r"Table~\ref{tab:catalogue} gives the mean of every detector.}",
        r"\label{tab:real}",
        r"\footnotesize\setlength{\tabcolsep}{3.4pt}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"Features & " + " & ".join(label for label, _ in groups) + r" & All & Wins"
        + r" & Tuned \\",
        r"Data sets & " + " & ".join(str(len(group)) for _, group in groups)
        + rf" & {len(datasets)} & & {len(datasets)} \\",
        r"\midrule",
    ]
    lines += [rf"{label} & {cells(name)} \\" for name, label in BASELINES.items()]
    lines.append(r"\midrule")
    lines += [rf"\code{{{name}}} & {cells(name)} \\" for name in shown]
    lines.append(r"\midrule")
    medians = [f"{np.median([average(name, group) for name in detectors]):.3f}"
               for _, group in groups]
    lines.append("Median detector & " + " & ".join(medians)
                 + f" & {numbers['realMedian']} & "
                 + f" & {numbers['tunedMedian']}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "real.tex").write_text("\n".join(lines) + "\n")

    # -- catalogue ---------------------------------------------------------------
    lines = [
        r"\begin{table*}[t]",
        r"\caption{The detectors of \tool{}. F: C = core mechanism of the source "
        r"implemented, I = interpretation of a short description. "
        r"\textsuperscript{y}: can use labelled anomalies; \textsuperscript{o}: "
        r"learns online. $\dagger$: source known to us only through the review. "
        r"Syn.\ and Real: mean AUC on the synthetic and the real benchmark of "
        r"Section~\ref{sec:benchmark}; $\ast$: mean over the data sets on which the "
        r"detector finished. For comparison, the nearest-neighbour "
        rf"baseline reaches {nn:.3f} and {overall['1-NN']:.3f}, the isolation "
        rf"forest {forest:.3f} and {overall['IsolationForest']:.3f}.}}",
        r"\label{tab:catalogue}",
        r"\footnotesize\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{0.93}",
        r"\begin{tabular}{@{}lllcccc@{}}",
        r"\toprule",
        r"Family & Class & Mechanism & Source & F & Syn. & Real \\",
        r"\midrule",
    ]
    for family, members in CATALOGUE.items():
        for i, (name, key, fidelity, extras) in enumerate(members):
            marks = "".join(rf"\textsuperscript{{{m}}}" for m in extras.replace("d", ""))
            source = rf"\cite{{{key}}}" + (r"\rlap{\textsuperscript{$\dagger$}}" if "d" in extras else "")
            lines.append(
                (family if i == 0 else "")
                + rf" & \code{{{name}}}{marks} & {model_info(name).summary} & {source} & "
                rf"{fidelity} & {synthetic[name]:.3f} & {overall[name]:.3f}"
                + (r"\rlap{\textsuperscript{$\ast$}}" if problems[name] else "") + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / "catalogue.tex").write_text("\n".join(lines) + "\n")

    # -- cross-language agreement and speed ---------------------------------------
    rows = [row for row in read("cross_language.csv") if row["model"] not in REWRITTEN]
    differences = np.array([float(row["max_abs_difference"]) for row in rows])
    agree = differences < 1e-9
    assert all(row["auc_rank_identical"] == "true" for row, ok in zip(rows, agree) if ok)
    numbers.update(
        parCases=len(rows), parAgree=int(agree.sum()),
        parMax=scientific(differences[agree].max()),
        parZero=int((differences == 0).sum()),
        parFixtures=141,  # cases in test/fixtures/parity of the JavaScript package
        speedRepeats=json.loads((RESULTS / "cross_language_meta.json").read_text())["repeats"])
    for letter, d in zip("ABC", ("2", "5", "10")):
        part = [row for row in rows if row["n_features"] == d]
        numbers[f"speedPy{letter}"] = f"{sum(float(r['python_fit_seconds']) for r in part):.1f}"
        numbers[f"speedJs{letter}"] = f"{sum(float(r['js_fit_seconds']) for r in part):.1f}"
    def ratio(d):
        return np.array([float(r["js_fit_seconds"]) / float(r["python_fit_seconds"])
                         for r in rows if r["n_features"] == d])

    numbers.update(speedJsFasterA=int((ratio("2") < 1).sum()),
                   speedPyFasterC=int((ratio("10") > 1).sum()),
                   speedRatioA=f"{np.median(ratio('2')):.1f}",
                   speedRatioC=f"{np.median(ratio('10')):.1f}")
    chaos = json.loads((RESULTS / "chaotic_check.json").read_text())
    numbers.update(
        chaosDiff=f"{chaos['unchanged']:.2f}",
        chaosFixed=scientific(chaos["with_numpy_start"]),
        chaosStart=chaos["start_coordinates_differing"],
        fmaShare=f"{100 * chaos['numpy_uniform_last_bit_share']:.0f}")

    # -- false alarms -----------------------------------------------------------------
    rows = [row for row in read("false_alarms.csv") if row["model"] not in REWRITTEN]
    runs = defaultdict(list)
    per_model = defaultdict(list)
    detected = defaultdict(list)
    seconds = defaultdict(float)
    for row in rows:
        key = (int(row["folds"]), row["contamination"])
        runs[key].append(float(row["false_alarm_rate"]))
        detected[key].append(float(row["detection_rate"]))
        per_model[key + (row["model"],)].append(float(row["false_alarm_rate"]))
        seconds[int(row["folds"])] += float(row["fit_seconds"])
    for letter, rate in zip("ABC", ("0.01", "0.05", "0.1")):
        numbers[f"faFolds{letter}"] = f"{100 * np.mean(runs[5, rate]):.1f}"
        numbers[f"faTrain{letter}"] = f"{100 * np.mean(runs[0, rate]):.1f}"
    def by_model(folds, rate):
        return np.array([np.mean(v) for (f, r, _), v in per_model.items()
                         if (f, r) == (folds, rate)])

    assert all((by_model(5, rate) <= 2 * float(rate)).all() for rate in ("0.01", "0.05", "0.1"))
    numbers.update(
        faRuns=len(runs[5, "0.01"]), faFits=thousands(len(rows)),
        faTrainOverA=int((by_model(0, "0.01") > 0.02).sum()),
        faTrainWorstA=f"{100 * by_model(0, '0.01').max():.0f}",
        detFoldsA=f"{100 * np.mean(detected[5, '0.01']):.0f}",
        detTrainA=f"{100 * np.mean(detected[0, '0.01']):.0f}",
        fitRatio=f"{seconds[5] / seconds[0]:.1f}")

    # -- sizes that are counted outside this script --------------------------------------
    custom = json.loads((RESULTS / "custom_detector.json").read_text())
    numbers.update(customAUC=f"{custom['roc_auc']:.3f}")
    meta = json.loads((RESULTS / "cross_language_meta.json").read_text())
    # The experiments ran with jsExpVersion. JS_RELEASE is the current release;
    # its library code differs from jsExpVersion only in the version string.
    numbers.update(jsVersion=JS_RELEASE, jsExpVersion=meta["javascript_version"],
                   pyOldVersion=meta["python_version"], nShared=len(classes) - len(REWRITTEN),
                   nRewritten=len(REWRITTEN), pyLines=thousands(6274),
                   jsLines=thousands(10873), pyTests=thousands(1365), jsTests=thousands(1636))

    (OUT / "numbers.tex").write_text(
        "% Written by experiments/make_tables.py. Do not edit.\n"
        + "".join(rf"\newcommand{{\{name}}}{{{value}}}" + "\n"
                  for name, value in sorted(numbers.items())))
    for name, value in sorted(numbers.items()):
        print(f"{name:16s} {value}")


if __name__ == "__main__":
    main()
