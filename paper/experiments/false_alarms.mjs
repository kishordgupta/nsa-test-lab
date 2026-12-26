// How much unseen normal data does `predict` flag, with and without
// calibration folds? Every detector, three kinds of data, three seeds and
// three values of `contamination`. Writes results/false_alarms.csv.
//
// Usage: npm install && node false_alarms.mjs        (uses nsa-od 0.1.1 from npm)
import { writeFileSync } from "node:fs";
import { RandomState, VERSION, buildModel, generateData, makeMoons, modelNames } from "nsa-od";

const RATES = [0.01, 0.05, 0.1];
const KINDS = ["moons", 2, 8]; // 2 and 8: number of features
const SEEDS = [0, 1, 2];

/** 1600 normal samples, shuffled. */
function normalData(kind, seed) {
  if (kind === "moons") return makeMoons(1600, { noise: 0.08, randomState: seed });
  return generateData({ nTrain: 1600, nFeatures: kind, randomState: seed }).XTrain;
}

/** Anomalies: uniform points around the moons, or the outliers of generateData. */
function anomalies(kind, seed) {
  if (kind === "moons") {
    return new RandomState(seed + 100).uniformMatrix(400, [-1.5, -1.0], [2.5, 1.5]);
  }
  const { XTest, yTest } = generateData({
    nTrain: 10,
    nTest: 800,
    nFeatures: kind,
    contamination: 0.5,
    randomState: seed + 100,
  });
  return XTest.filterRows(yTest);
}

const share = (labels) => labels.reduce((total, label) => total + label, 0) / labels.length;

const rows = ["model,data,seed,folds,contamination,false_alarm_rate,detection_rate,fit_seconds"];
for (const name of modelNames()) {
  for (const kind of KINDS) {
    for (const seed of SEEDS) {
      const X = normalData(kind, seed);
      const XTrain = X.sliceRows(0, 300); // 300 rows to train on
      const XNew = X.sliceRows(600); // 1000 unseen normal rows
      const XAnomalies = anomalies(kind, seed);
      for (const folds of [5, null]) {
        for (const contamination of RATES) {
          const model = buildModel(name, { contamination, calibrationFolds: folds, randomState: seed });
          const start = performance.now();
          model.fit(XTrain);
          const seconds = (performance.now() - start) / 1000;
          rows.push(
            [
              name,
              kind,
              seed,
              folds ?? 0,
              contamination,
              share(model.predict(XNew)).toFixed(5),
              share(model.predict(XAnomalies)).toFixed(5),
              seconds.toFixed(4),
            ].join(","),
          );
        }
      }
    }
  }
  console.log(name);
}
writeFileSync(new URL("./results/false_alarms.csv", import.meta.url), rows.join("\n") + "\n");
console.log(`nsa-od (JavaScript) ${VERSION}: ${rows.length - 1} fits`);
