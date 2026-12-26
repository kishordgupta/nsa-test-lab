// Takes the screenshot of the browser demo (figures/demo.png): opens the live
// page in headless Chrome, loads the sample CSV file and captures the two
// panels at a scale factor of 2.
//
// Usage: node capture_demo.mjs      (needs Node.js 22 or later and Chrome;
//        set CHROME to the browser's path if it is not in the default place)
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const URL_DEMO = process.env.DEMO_URL ?? "https://kishordgupta.github.io/nsa-od-js/demo/";
const CHROME =
  process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const PORT = 9333;
const WIDTH = 1160;

const profile = mkdtempSync(join(tmpdir(), "demo-capture-"));
const chrome = spawn(
  CHROME,
  [
    "--headless=new",
    `--remote-debugging-port=${PORT}`,
    `--user-data-dir=${profile}`,
    "--hide-scrollbars",
    "--no-first-run",
    "about:blank",
  ],
  { stdio: "ignore" },
);

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function pageSocket() {
  for (let attempt = 0; attempt < 50; attempt++) {
    try {
      const targets = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
      const page = targets.find((target) => target.type === "page");
      if (page) return new WebSocket(page.webSocketDebuggerUrl);
    } catch {
      // Chrome is still starting.
    }
    await sleep(200);
  }
  throw new Error("Chrome did not start");
}

try {
  const socket = await pageSocket();
  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve);
    socket.addEventListener("error", reject);
  });
  let nextId = 0;
  const pending = new Map();
  socket.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    const waiter = pending.get(message.id);
    if (!waiter) return;
    pending.delete(message.id);
    if (message.error) waiter.reject(new Error(message.error.message));
    else waiter.resolve(message.result);
  });
  const send = (method, params = {}) =>
    new Promise((resolve, reject) => {
      const id = ++nextId;
      pending.set(id, { resolve, reject });
      socket.send(JSON.stringify({ id, method, params }));
    });

  await send("Emulation.setDeviceMetricsOverride", {
    width: WIDTH,
    height: 1500,
    deviceScaleFactor: 2,
    mobile: false,
  });
  await send("Page.navigate", { url: URL_DEMO });

  // In the page: wait for the first fit, load the sample, wait for its fit.
  const inPage = async () => {
    const until = async (test) => {
      for (let i = 0; i < 200 && !test(); i++) await new Promise((r) => setTimeout(r, 100));
      if (!test()) throw new Error("the demo did not respond");
    };
    const text = (id) => document.getElementById(id)?.textContent ?? "";
    await until(() => document.readyState === "complete" && /\d/.test(text("count")));
    await document.fonts.ready;
    document.getElementById("load-sample").click();
    await until(() => text("csv-status").includes("normal rows"));
    await new Promise((r) => setTimeout(r, 400));
    const box = document.querySelector("main .layout").getBoundingClientRect();
    return JSON.stringify({
      x: box.x + scrollX,
      y: box.y + scrollY,
      width: box.width,
      height: box.height,
      status: text("csv-status"),
      library: text("source"),
      stats: [...document.querySelectorAll("dl > *")]
        .filter((element) => !element.hidden)
        .map((element) => element.textContent),
    });
  };
  let state;
  for (let attempt = 0; ; attempt++) {
    const result = await send("Runtime.evaluate", {
      expression: `(${inPage})()`,
      awaitPromise: true,
      returnByValue: true,
    });
    if (!result.exceptionDetails) {
      state = JSON.parse(result.result.value);
      break;
    }
    // The page was still navigating.
    if (attempt === 20) throw new Error(result.exceptionDetails.exception?.description);
    await sleep(500);
  }

  const margin = 12;
  const shot = await send("Page.captureScreenshot", {
    format: "png",
    captureBeyondViewport: true,
    clip: {
      x: state.x + 24 - margin, // The layout has 24 pixels of padding at each side.
      y: state.y - margin,
      width: state.width - 48 + 2 * margin,
      height: state.height + 2 * margin,
      scale: 1,
    },
  });
  writeFileSync(new URL("demo.png", import.meta.url), Buffer.from(shot.data, "base64"));
  console.log(state.library, "|", state.status);
  console.log(state.stats.join(" | "));
  socket.close();
} finally {
  chrome.kill();
  await sleep(300);
  rmSync(profile, { recursive: true, force: true });
}
