// See chaotic_check.py.
import { readFileSync, writeFileSync } from "node:fs";
import { ChaoticNSA, RandomState } from "nsa-od";

const dir = new URL("./results/", import.meta.url);
const { X_train, X_test, models } = JSON.parse(
  readFileSync(new URL("cross_language.json", dir), "utf8"),
).cases["10"];
const recorded = JSON.parse(readFileSync(new URL("chaotic_recorded.json", dir), "utf8"));

const view = new DataView(new ArrayBuffer(8));
const hex = (x) => (view.setFloat64(0, x), view.getBigUint64(0).toString(16).padStart(16, "0"));
const unhex = (h) => (view.setBigUint64(0, BigInt("0x" + h)), view.getFloat64(0));

function difference() {
  const model = new ChaoticNSA({ randomState: 0, calibrationFolds: null }).fit(X_train);
  const scores = model.decisionFunction(X_test);
  return Math.max(...models.ChaoticNSA.scores.map((s, i) => Math.abs(s - scores[i])));
}

const unchanged = difference();
console.log("largest score difference");
console.log("  unchanged:                          ", unchanged);

// 1. Start the logistic map where NumPy starts it.
const uniformArray = RandomState.prototype.uniformArray;
let next = 0;
let startBits = 0;
RandomState.prototype.uniformArray = function (n, low, high) {
  const own = uniformArray.call(this, n, low, high);
  if (low !== 0.05 || high !== 0.95) return own;
  const theirs = recorded.starts[next++].map(unhex);
  theirs.forEach((value, i) => {
    if (value !== own[i]) startBits++;
    own[i] = value;
  });
  return own;
};
const withStart = difference();
console.log("  with NumPy's starting point:        ", withStart);

// 2. Also use NumPy's arcsine.
const asin = Math.asin;
let calls = 0;
let asinBits = 0;
Math.asin = (x) => {
  const own = asin(x);
  const theirs = recorded.arcsin[hex(x)];
  if (theirs === undefined) throw new Error("arcsin input not seen in Python");
  calls++;
  if (hex(own) !== theirs) asinBits++;
  return unhex(theirs);
};
next = 0;
startBits = 0;
const withBoth = difference();
console.log("  with NumPy's start and arcsine:     ", withBoth);
console.log(`${startBits} of ${recorded.starts[0].length} starting coordinates differ in the last bit`);
console.log(`${asinBits} of ${calls} arcsine results differ in the last bit`);
writeFileSync(
  new URL("chaotic_check.json", dir),
  JSON.stringify({
    unchanged,
    with_numpy_start: withStart,
    with_numpy_start_and_arcsine: withBoth,
    start_coordinates_differing: startBits,
    start_coordinates: recorded.starts[0].length,
    arcsine_results_differing: asinBits,
    arcsine_calls: calls,
    numpy_uniform_last_bit_share: recorded.numpy_uniform_last_bit_share,
  }),
);
