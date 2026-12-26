// JavaScript half of the cross-language comparison.
//
// Reads results/cross_language.json (written by cross_language.py), fits the
// same detectors on the same data with the same seed, and writes the largest
// difference between the two sets of scores and both fit times to
// results/cross_language.csv.
//
// Usage: npm install && node cross_language.mjs      (uses nsa-od 0.1.1 from npm)
import { readFileSync, writeFileSync } from "node:fs";
import { VERSION, buildModel, modelNames } from "nsa-od";

const dir = new URL("./results/", import.meta.url);
const input = JSON.parse(readFileSync(new URL("cross_language.json", dir), "utf8"));
const median = (values) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];

const rows = [
  "n_features,model,max_abs_difference,max_abs_score,identical_scores,auc_rank_identical,python_fit_seconds,js_fit_seconds",
];
for (const [nFeatures, { X_train, X_test, models }] of Object.entries(input.cases)) {
  for (const name of modelNames()) {
    const seconds = [];
    let model;
    for (let i = 0; i < input.repeats; i++) {
      model = buildModel(name, { randomState: 0, calibrationFolds: null });
      const start = performance.now();
      model.fit(X_train);
      seconds.push((performance.now() - start) / 1000);
    }
    const scores = Array.from(model.decisionFunction(X_test));
    const reference = models[name].scores;
    let worst = 0;
    let largest = 0;
    let identical = 0;
    for (let i = 0; i < scores.length; i++) {
      worst = Math.max(worst, Math.abs(scores[i] - reference[i]));
      largest = Math.max(largest, Math.abs(reference[i]));
      if (scores[i] === reference[i]) identical += 1;
    }
    const order = (values) =>
      values.map((_, i) => i).sort((a, b) => values[a] - values[b] || a - b);
    const sameOrder = order(scores).join() === order(reference).join();
    rows.push(
      [
        nFeatures,
        name,
        worst.toExponential(3),
        largest.toFixed(4),
        identical,
        sameOrder,
        models[name].fit_seconds.toFixed(5),
        median(seconds).toFixed(5),
      ].join(","),
    );
    console.log(nFeatures, name, worst.toExponential(2), median(seconds).toFixed(4));
  }
}
writeFileSync(new URL("cross_language.csv", dir), rows.join("\n") + "\n");
writeFileSync(
  new URL("cross_language_meta.json", dir),
  JSON.stringify({
    python_version: input.python_version,
    javascript_version: VERSION,
    repeats: input.repeats,
  }),
);
console.log(`nsa-od (JavaScript) ${VERSION}, Python ${input.python_version}`);
