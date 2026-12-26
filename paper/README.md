# Experiments of the nsa-od paper

The scripts behind every number, table and figure of the paper that
describes this library and its JavaScript port
([nsa-od-js](https://github.com/kishordgupta/nsa-od-js)), and the results
they produced. The library itself does not need this folder.

| Path | Content |
| --- | --- |
| `experiments/` | One script per experiment |
| `experiments/results/` | Their output |
| `experiments/make_tables.py` | Reads `results/` and writes the tables and the quoted numbers to `generated/` |
| `generated/` | The tables (LaTeX) and `numbers.tex`, one macro per number quoted in the text |
| `figures/` | `make_figures.py` draws the figures; `capture_demo.mjs` takes the screenshot of the demo |

## Experiments

| Script | Question | Results |
| --- | --- | --- |
| `nsa-benchmark` (ships with the package) | AUC of every detector on 15 synthetic data sets | `synthetic.csv` |
| `benchmark_collections.py` | AUC with default parameters on the 49 data sets of the PyOD and ADBench collections, 5 splits, against four baselines | `collections/`, `collections_summary.csv` |
| `benchmark_tuned.py` | The same after a random search over the parameters, with the same budget for the baselines | `tuned/`, `tuned_configurations.json`, `tuned_summary.csv` |
| `benchmark_cold_start.py` | The same with 10, 25, 50 and 100 normal training rows, on the original features and on two principal components | `cold_start/`, `cold_start_summary.csv` |
| `cross_language.py`, `cross_language.mjs` | Do the Python and the JavaScript package give the same scores, and how fast is each? | `cross_language.csv`, `cross_language_meta.json` |
| `chaotic_check.py`, `chaotic_check.mjs` | Why one detector differs between the two packages | `chaotic_check.json` |
| `false_alarms.mjs` | False alarm rate of a threshold placed on training scores and of a cross-fitted one | `false_alarms.csv` |
| `custom_detector.py` | A new detector written against the base class | `custom_detector.json` |

In the three benchmarks on public data, training sees normal rows only.
`collections/`, `tuned/` and `cold_start/` hold one file per data set and
split. A method has a mean on a data set only if every split gave a score;
a fit that ran into the time limit has the status `too long`.

`benchmark_tuned.py` tries the default configuration and 19 random ones
for every detector and every baseline, the same ones on every data set
(`tuned_configurations.json`). It records the AUC on two halves of the
test set, so that `make_tables.py` can select a configuration on one half
and score it on the other. Selecting a configuration uses labelled
anomalies; training does not.

## Running them again

Needs Python with `nsa-od` 2.0.1, scikit-learn and matplotlib, and Node.js
22 or later.

```bash
cd experiments
npm install                                  # nsa-od 0.1.1 from npm, see below
nsa-benchmark --seeds 0,1,2                  # then copy reports/results.csv to results/synthetic.csv
sh get_data.sh data                          # 64 files, 86 MB, from the PyOD and ADBench repositories
python benchmark_collections.py data/pyod data/adbench
python benchmark_tuned.py data/pyod data/adbench --configs 20 --jobs 12   # many hours
python benchmark_cold_start.py data/pyod data/adbench --jobs 4
python cross_language.py && node cross_language.mjs
python chaotic_check.py && node chaotic_check.mjs
node false_alarms.mjs
python custom_detector.py
python make_tables.py
cd ../figures && python make_figures.py
```

The public-data benchmarks were recorded with version 1.1.0 of the Python
package. Version 2.0.0 rewrote eight detectors to follow their papers
(`AINSA`, `ANSA`, `AntigenNSA`, `MatrixNSA`, `MNSA`, `NSSAC`, `ODNSA` and
`OALIDetector`). Their rows in `collections/`, `tuned/` and `cold_start/`
were computed again with version 2.0.1, which differs from 2.0.0 by one fix
in `AntigenNSA`; the rows of the other detectors and of the baselines, which
did not change, were kept. `--models A,B` on the three benchmark scripts
does this: it runs the named methods again and keeps the other rows of a
file that exists. `synthetic.csv` is from version 2.0.0.

The comparison of the two languages and the false-alarm experiment were
recorded with version 1.1.0 of the Python package and version 0.1.1 of the
JavaScript package. The JavaScript package still has the earlier form of
the eight rewritten classes, so `make_tables.py` and `make_figures.py`
leave these classes out of the two experiments (`REWRITTEN` in both
scripts). Version 0.1.2 of the JavaScript package differs from 0.1.1 only
in its version string and its documentation.

The three benchmark scripts take data set names and `--seeds`, write one
file per data set and split, and skip the files that exist, so a run can
be spread over processes and resumed. They stop a fit by wall-clock time
(ten minutes with default parameters, two minutes for the other
configurations and for the cold start), so which slow fits are cut
depends on the machine and on what else it is doing. The recorded runs
shared an Apple M3 Max with other jobs.

Run the cross-language timing on an idle machine. Its two large
intermediate files (`results/cross_language.json`,
`results/chaotic_recorded.json`) are not in the repository; the scripts
write them again. The data sets are not in the repository either.
