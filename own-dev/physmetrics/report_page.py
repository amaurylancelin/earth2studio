# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Write a file-openable HTML page for one physmetrics campaign directory.

The page reads the ``.npz`` score series already on disk. It does not rerun
forecasts. The file offers the absolute score, the model-minus-ERA5 anomaly,
and the slope of that anomaly per day, in a light or dark theme.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np

METRICS = (
    ("dry_mass", "Dry mass", "kg m⁻²"),
    ("water", "Column water", "kg m⁻²"),
    ("energy", "Total energy", "J m⁻²"),
    ("geostrophic_500", "Geostrophic RMSE at 500 hPa", "m s⁻¹"),
    ("hydrostatic_500_850", "Hydrostatic RMSE 500–850 hPa", "m² s⁻²"),
    ("u50_jet", "Tropical 50 hPa jet", "m s⁻¹"),
    ("column_d", "Column hydrostatic D", "m² s⁻²"),
)
COLOURS = {
    "wn2": "#1b9e77",
    "aurora": "#d95f02",
    "fcn3": "#7570b3",
    "atlas": "#e7298a",
    "sfno": "#66a61e",
    "era5": "#444444",
}


def write_page(campaign_dir: Path, title: str) -> None:
    """Write ``index.html`` beside the model score files in ``campaign_dir``."""
    payload = _payload(campaign_dir)
    page = _PAGE.replace(
        "/*__DATA__*/",
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
    )
    page = page.replace("/*__TITLE__*/", html.escape(title))
    target = campaign_dir / "index.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".writing")
    temporary.write_text(page)
    temporary.replace(target)
    print(f"wrote {target}")


def _metrics() -> list[dict[str, str]]:
    rows = [
        {"id": key, "name": name, "unit": unit, "label": f"{name} ({unit})"}
        for key, name, unit in METRICS
    ]
    rows.append(
        {
            "id": "layer_share",
            "name": "Share of D² by layer",
            "unit": "fraction",
            "label": "Share of D² by layer",
        }
    )
    return rows


def _payload(campaign_dir: Path) -> dict[str, object]:
    models: dict[str, dict[str, object]] = {}
    metrics = _metrics()
    if not campaign_dir.exists():
        return {"models": models, "metrics": metrics}
    for path in sorted(campaign_dir.glob("*/*.npz")):
        if ".m" in path.stem:
            continue
        store = np.load(path, allow_pickle=True)
        model = path.parent.name
        entry = models.setdefault(
            model, {"colour": COLOURS.get(model, "#333333"), "ics": {}}
        )
        ic = path.stem
        scored: dict[str, dict[str, object]] = {}
        for key, _name, _unit in METRICS:
            model_key = f"model_{key}"
            era_key = f"era_{key}"
            if model_key not in store.files:
                continue
            era_values = (
                np.asarray(store[era_key]).tolist() if era_key in store.files else []
            )
            scored[key] = {
                "model": np.asarray(store[model_key]).tolist(),
                "era": era_values,
            }
        if "layers" in store.files and "model_hydrostatic_mean_square" in store.files:
            layers = [str(item) for item in store["layers"].tolist()]
            era_layers = (
                np.asarray(store["era_hydrostatic_mean_square"]).tolist()
                if "era_hydrostatic_mean_square" in store.files
                else []
            )
            scored["layer_share"] = {
                "layers": layers,
                "model": np.asarray(store["model_hydrostatic_mean_square"]).tolist(),
                "era": era_layers,
            }
        ics = entry["ics"]
        assert isinstance(ics, dict)
        ics[ic] = {
            "lead": np.asarray(store["lead_hours"], dtype=float).tolist(),
            "failed": (
                None if not bool(store["failed"]) else float(store["failed_lead"])
            ),
            "metrics": scored,
        }
    return {"models": models, "metrics": metrics}


_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Physmetrics /*__TITLE__*/</title>
<script>
try {
  var storedTheme = localStorage.getItem("physmetrics-theme");
  var theme = storedTheme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  document.documentElement.dataset.theme = theme;
} catch (error) {
  document.documentElement.dataset.theme = "light";
}
</script>
<style>
:root {
  color-scheme: light;
  --bg: #f4f1ea;
  --ink: #1d1c19;
  --muted: #5e5a53;
  --panel: #fffdf9;
  --line: #ddd6ca;
  --grid: #e7e0d4;
  --frame: #b7b0a4;
  --zero: #8a847a;
  --chip: #ece6dc;
  --accent: #1f5fbf;
  --tip: #fffdf9;
}
html[data-theme="dark"] {
  color-scheme: dark;
  --bg: #14161b;
  --ink: #eceae6;
  --muted: #b0aba3;
  --panel: #1c1f26;
  --line: #343944;
  --grid: #2a2f38;
  --frame: #596173;
  --zero: #b7beca;
  --chip: #262b34;
  --accent: #9ec1ff;
  --tip: #262b34;
}
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font: 15px/1.45 system-ui, sans-serif;
}
main { margin: 0 auto; padding: 24px; max-width: 1180px; }
header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; }
h1 { font-size: 22px; font-weight: 620; margin: 0; letter-spacing: -0.01em; }
button, select { font: inherit; color: var(--ink); background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 4px 10px; }
button { cursor: pointer; }
button:hover, select:hover { border-color: var(--frame); }
button:focus-visible, select:focus-visible, input:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.note { color: var(--muted); max-width: 85ch; }
.controls { display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center; margin: 14px 0; }
.controls label { display: inline-flex; align-items: center; gap: 6px; }
#models { display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 10px; }
#models label { display: inline-flex; align-items: center; gap: 6px; background: var(--chip); border-radius: 999px; padding: 4px 10px; }
.dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
.status { color: var(--muted); font-size: 12px; }
#subtitle { min-height: 1.4em; margin: 0 0 8px; }
#stage { position: relative; }
canvas { width: 100%; display: block; border-radius: 10px; cursor: crosshair; }
#tip {
  position: absolute; z-index: 2; pointer-events: none; white-space: pre-line;
  background: var(--tip); color: var(--ink); border: 1px solid var(--line);
  border-radius: 8px; padding: 6px 8px; font-size: 12px; max-width: 280px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.12);
}
#legend { display: flex; flex-wrap: wrap; gap: 8px 16px; list-style: none; padding: 8px 0 0; margin: 0; }
#legend li { display: inline-flex; align-items: center; }
.swatch { width: 22px; height: 4px; display: inline-block; margin-right: 6px; border-radius: 2px; }
.swatch.dashed { height: 0; border-top: 3px dashed; background: none !important; border-radius: 0; }
table { border-collapse: collapse; margin-top: 14px; font-size: 13px; font-variant-numeric: tabular-nums; }
caption { caption-side: bottom; text-align: left; color: var(--muted); padding-top: 8px; max-width: 85ch; }
th, td { padding: 5px 12px; border-bottom: 1px solid var(--line); text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--muted); font-weight: 600; }
</style>
</head>
<body data-campaign="/*__TITLE__*/">
<main>
<header>
  <h1>Physical consistency, /*__TITLE__*/</h1>
  <button id="theme" type="button">Dark mode</button>
</header>
<p class="note">Absolute is the score at each lead time. Anomaly is the model minus ERA5. Drift is the slope of that anomaly, per day. The band is the standard error across members for one date, and the standard deviation across dates for a mean. ERA5 is scored on each model's grid and levels. A cross marks a date that blew up.</p>
<div class="controls">
  <label>Metric <select id="metric"></select></label>
  <label>View <select id="view">
    <option value="absolute">Absolute</option>
    <option value="anomaly">Anomaly (model − ERA5)</option>
    <option value="drift">Drift (slope / day)</option>
  </select></label>
  <label>Initial condition <select id="ic"></select></label>
  <label title="One pair of axes. Uncheck for a panel per model, each with its own y-scale."><input id="overlay" type="checkbox" checked/> Overlay models</label>
  <label title="Average only dates every selected model has finished for this score."><input id="common" type="checkbox" checked/> Shared initial conditions<span id="common-count"></span></label>
  <label title="Keep a spike from flattening the axis."><input id="robust" type="checkbox" checked/> Robust y-scale</label>
</div>
<p id="models"></p>
<p id="subtitle" class="note"></p>
<div id="stage">
  <canvas id="chart"></canvas>
  <div id="tip" hidden></div>
</div>
<ul id="legend"></ul>
<table id="summary" hidden></table>
</main>
<script>
const DATA = /*__DATA__*/;
const CAMPAIGN = document.body.dataset.campaign;
const metricSelect = document.getElementById("metric");
const viewSelect = document.getElementById("view");
const icSelect = document.getElementById("ic");
const overlayBox = document.getElementById("overlay");
const commonBox = document.getElementById("common");
const robustBox = document.getElementById("robust");
const modelRow = document.getElementById("models");
const subtitle = document.getElementById("subtitle");
const stage = document.getElementById("stage");
const canvas = document.getElementById("chart");
const tip = document.getElementById("tip");
const legend = document.getElementById("legend");
const summary = document.getElementById("summary");
const themeButton = document.getElementById("theme");
const ctx = canvas.getContext("2d");
let hoverPoints = [];
let widthSeen = 0;

// pure:start
function avg(values) {
  let sum = 0;
  for (let i = 0; i < values.length; i++) sum += values[i];
  return sum / values.length;
}
function sampleStd(values) {
  const mean = avg(values);
  let square = 0;
  for (let i = 0; i < values.length; i++) {
    const delta = values[i] - mean;
    square += delta * delta;
  }
  return Math.sqrt(square / (values.length - 1));
}
function scalarStats(step) {
  const source = Array.isArray(step) ? step : [step];
  const values = [];
  for (let i = 0; i < source.length; i++) {
    const value = Number(source[i]);
    if (Number.isFinite(value)) values.push(value);
  }
  if (!values.length) return {mean: NaN, sem: NaN};
  const mean = avg(values);
  if (values.length < 2) return {mean: mean, sem: NaN};
  let square = 0;
  for (let i = 0; i < values.length; i++) {
    const delta = values[i] - mean;
    square += delta * delta;
  }
  return {mean: mean, sem: Math.sqrt(square / (values.length - 1) / values.length)};
}
function slopePerDay(hours, values) {
  let n = 0;
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < hours.length; i++) {
    if (!Number.isFinite(values[i])) continue;
    const x = hours[i] / 24;
    const y = values[i];
    n += 1;
    sx += x;
    sy += y;
    sxx += x * x;
    sxy += x * y;
  }
  const den = n * sxx - sx * sx;
  if (n < 2 || den === 0) return NaN;
  return (n * sxy - sx * sy) / den;
}
function windowMean(hours, values, windowDays) {
  const points = [];
  for (let i = 0; i < hours.length; i++) {
    if (Number.isFinite(values[i])) points.push({day: hours[i] / 24, value: values[i]});
  }
  if (!points.length) return NaN;
  let minDay = points[0].day;
  let maxDay = points[0].day;
  for (let i = 1; i < points.length; i++) {
    minDay = Math.min(minDay, points[i].day);
    maxDay = Math.max(maxDay, points[i].day);
  }
  const start = maxDay - windowDays;
  const used = start <= minDay ? points : points.filter(point => point.day >= start - 1e-9);
  return avg(used.map(point => point.value));
}
function fullSample(line) {
  let full = 0;
  for (let i = 0; i < line.n.length; i++) if (line.n[i] > full) full = line.n[i];
  const hours = [];
  const values = [];
  for (let i = 0; i < line.lead.length; i++) {
    if (line.n[i] === full && Number.isFinite(line.anomaly[i])) {
      hours.push(line.lead[i]);
      values.push(line.anomaly[i]);
    }
  }
  if (hours.length >= 2) return {hours: hours, values: values};
  const fallbackHours = [];
  const fallbackValues = [];
  for (let i = 0; i < line.lead.length; i++) {
    if (Number.isFinite(line.anomaly[i])) {
      fallbackHours.push(line.lead[i]);
      fallbackValues.push(line.anomaly[i]);
    }
  }
  return {hours: fallbackHours, values: fallbackValues};
}
function formatDay(hour) {
  const day = hour / 24;
  const rounded = Math.round(day);
  const text = Math.abs(day - rounded) < 1e-6 ? String(rounded) : day.toFixed(1);
  return text + " d";
}
function formatNum(value) {
  if (!Number.isFinite(value)) return "—";
  const abs = Math.abs(value);
  if (abs !== 0 && (abs >= 1e5 || abs < 1e-2)) return value.toExponential(2);
  if (abs >= 100) return value.toFixed(2);
  if (abs >= 1) return value.toFixed(3);
  return value.toFixed(4);
}
function formatTick(value, step) {
  if (!Number.isFinite(value)) return "";
  const span = Number.isFinite(step) && step > 0 ? step : Math.abs(value) || 1;
  const magnitude = Math.max(Math.abs(value), span, 1e-12);
  const decimals = Math.max(0, Math.ceil(-Math.log10(span)));
  if (magnitude >= 1e6 || decimals > 4) {
    const digits = Math.min(6, Math.max(2, Math.ceil(Math.log10(magnitude / span)) + 1));
    const text = value.toExponential(digits);
    return Number(text) === 0 ? "0" : text;
  }
  const text = value.toFixed(Math.min(4, decimals));
  return Number(text) === 0 ? text.replace("-", "") : text;
}
function leadLabel(hours) {
  const day = Math.floor(hours / 24 + 1e-9);
  const rest = hours - day * 24;
  if (Math.abs(rest) < 1e-6) return "day " + day;
  const restText = Math.abs(rest - Math.round(rest)) < 1e-6 ? String(Math.round(rest)) : rest.toFixed(1);
  return "day " + day + " + " + restText + " h";
}
function formatIc(id) {
  const match = /^([0-9]{4})([0-9]{2})([0-9]{2})T([0-9]{2})([0-9]{2})/.exec(id);
  if (!match) return id;
  return match[1] + "-" + match[2] + "-" + match[3] + " " + match[4] + ":" + match[5];
}
function niceTicks(min, max) {
  if (!(max > min)) return {ticks: [min], step: 1};
  const step0 = (max - min) / 4;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const err = step0 / mag;
  let nice = 1;
  if (err >= 7.5) nice = 10;
  else if (err >= 3.5) nice = 5;
  else if (err >= 1.5) nice = 2;
  const step = nice * mag;
  const first = Math.ceil((min - step * 1e-8) / step);
  const last = Math.floor((max + step * 1e-8) / step);
  const ticks = [];
  for (let i = first; i <= last && ticks.length < 12; i++) ticks.push(i * step);
  return {ticks: ticks.length ? ticks : [min, max], step: step};
}
function dayTicks(maxHour) {
  const maxDay = maxHour / 24;
  let minor = 6;
  let major = 24;
  if (maxDay > 18 && maxDay <= 45) { minor = 24; major = 120; }
  else if (maxDay > 45) { minor = 24; major = 240; }
  const ticks = [];
  const n = Math.floor((maxHour + 1e-6) / minor);
  for (let i = 0; i <= n; i++) {
    const hour = i * minor;
    ticks.push({hour: hour, major: hour % major === 0});
  }
  if (maxHour - n * minor > major * 0.35) ticks.push({hour: maxHour, major: true});
  return ticks;
}
function yRange(values, robust, includeZero) {
  const finite = values.filter(Number.isFinite);
  if (!finite.length) return {lo: 0, hi: 1, clipped: false};
  let lo = Math.min(...finite);
  let hi = Math.max(...finite);
  let clipped = false;
  if (robust && finite.length >= 8) {
    const sorted = finite.slice().sort((a, b) => a - b);
    const at = p => sorted[Math.round(p * (sorted.length - 1))];
    const p5 = at(0.05);
    const p95 = at(0.95);
    const span = Math.max(p95 - p5, Math.abs(p95) * 1e-9, 1e-12);
    if (hi - lo > 20 * span) {
      lo = p5;
      hi = p95;
      clipped = true;
    }
  }
  if (includeZero) {
    lo = Math.min(lo, 0);
    hi = Math.max(hi, 0);
  }
  if (!(hi > lo)) {
    const pad = Math.abs(lo) * 0.05 || 1;
    return {lo: lo - pad, hi: hi + pad, clipped: clipped};
  }
  const pad = (hi - lo) * 0.08;
  return {lo: lo - pad, hi: hi + pad, clipped: clipped};
}
function aggregateCurves(ics, key) {
  const curves = ics.map(ic => {
    const block = ic.metrics[key];
    const mean = [];
    const sem = [];
    const era = [];
    for (let index = 0; index < ic.lead.length; index++) {
      const stats = scalarStats(block.model[index]);
      mean.push(stats.mean);
      sem.push(stats.sem);
      const eraStep = block.era ? block.era[index] : NaN;
      era.push(scalarStats(eraStep === undefined ? NaN : eraStep).mean);
    }
    return {lead: ic.lead, mean: mean, sem: sem, era: era};
  });
  const leadSet = new Set();
  curves.forEach(curve => curve.lead.forEach(hour => leadSet.add(hour)));
  const lead = [...leadSet].sort((a, b) => a - b);
  const maps = curves.map(curve => {
    const map = new Map();
    curve.lead.forEach((hour, index) => map.set(hour, index));
    return map;
  });
  const out = {lead: lead, mean: [], era: [], spread: [], anomaly: [], anomalySpread: [], n: []};
  lead.forEach(hour => {
    const rows = [];
    curves.forEach((curve, index) => {
      const at = maps[index].get(hour);
      if (at === undefined || !Number.isFinite(curve.mean[at])) return;
      rows.push({mean: curve.mean[at], sem: curve.sem[at], era: curve.era[at]});
    });
    if (!rows.length) {
      out.mean.push(NaN);
      out.era.push(NaN);
      out.spread.push(NaN);
      out.anomaly.push(NaN);
      out.anomalySpread.push(NaN);
      out.n.push(0);
      return;
    }
    const means = rows.map(row => row.mean);
    const anomalies = [];
    rows.forEach(row => {
      if (Number.isFinite(row.mean) && Number.isFinite(row.era)) anomalies.push(row.mean - row.era);
    });
    const eras = rows.map(row => row.era).filter(Number.isFinite);
    out.mean.push(avg(means));
    out.era.push(eras.length ? avg(eras) : NaN);
    out.anomaly.push(anomalies.length ? avg(anomalies) : NaN);
    out.n.push(rows.length);
    if (rows.length === 1) {
      out.spread.push(rows[0].sem);
      out.anomalySpread.push(rows[0].sem);
    } else {
      out.spread.push(sampleStd(means));
      out.anomalySpread.push(anomalies.length >= 2 ? sampleStd(anomalies) : NaN);
    }
  });
  return out;
}
function erasAgree(lines) {
  if (lines.length <= 1) return true;
  const maps = lines.map(line => {
    const map = new Map();
    line.lead.forEach((hour, index) => {
      if (Number.isFinite(line.era[index])) map.set(hour, line.era[index]);
    });
    return map;
  });
  const common = [...maps[0].keys()].filter(hour => maps.every(map => map.has(hour)));
  if (common.length < 2) return false;
  let maxDelta = 0;
  let scale = 0;
  common.forEach(hour => {
    const vals = maps.map(map => map.get(hour));
    maxDelta = Math.max(maxDelta, Math.max(...vals) - Math.min(...vals));
    scale = Math.max(scale, Math.abs(vals[0]));
  });
  let lo = Infinity;
  let hi = -Infinity;
  lines.forEach(line => line.mean.forEach(value => {
    if (!Number.isFinite(value)) return;
    lo = Math.min(lo, value);
    hi = Math.max(hi, value);
  }));
  const modelRange = hi > lo ? hi - lo : 0;
  return maxDelta <= Math.max(1e-4, 1e-4 * scale, 0.02 * modelRange);
}
function layerVector(step) {
  if (!Array.isArray(step) || !step.length) return null;
  if (Array.isArray(step[0])) {
    const width = step[0].length;
    const mean = [];
    for (let i = 0; i < width; i++) {
      const vals = [];
      for (let member = 0; member < step.length; member++) {
        const value = Number(step[member][i]);
        if (Number.isFinite(value)) vals.push(value);
      }
      mean.push(vals.length ? avg(vals) : NaN);
    }
    return mean;
  }
  return step.map(Number);
}
function lastFiniteVector(series) {
  if (!Array.isArray(series)) return null;
  for (let i = series.length - 1; i >= 0; i--) {
    const vec = layerVector(series[i]);
    if (vec && vec.some(Number.isFinite)) return vec;
  }
  return null;
}
function meanShare(ics, which) {
  const vectors = [];
  let layers = null;
  ics.forEach(ic => {
    const block = ic.metrics.layer_share;
    if (!block) return;
    layers = block.layers;
    const vec = lastFiniteVector(block[which]);
    if (vec) vectors.push(vec);
  });
  if (!layers || !vectors.length) return null;
  const mean = [];
  for (let i = 0; i < layers.length; i++) {
    const vals = vectors.map(vec => vec[i]).filter(Number.isFinite);
    mean.push(vals.length ? avg(vals) : 0);
  }
  const total = mean.reduce((sum, value) => sum + value, 0) || 1;
  return {layers: layers, share: mean.map(value => value / total)};
}
// pure:end

function recall(key) {
  try { return localStorage.getItem("physmetrics-" + CAMPAIGN + "-" + key); }
  catch (error) { return null; }
}
function remember(key, value) {
  try { localStorage.setItem("physmetrics-" + CAMPAIGN + "-" + key, value); }
  catch (error) { /* a file URL may refuse storage */ }
}
function orderedModels() {
  const rank = {wn2: 0, aurora: 1, fcn3: 2, atlas: 3, sfno: 4};
  return Object.keys(DATA.models).sort((a, b) => (rank[a] ?? 100) - (rank[b] ?? 100) || a.localeCompare(b));
}
function selectedModels() {
  return [...modelRow.querySelectorAll("input")].filter(box => box.checked).map(box => box.dataset.model);
}
function icsFor(name, metricId) {
  const model = DATA.models[name];
  if (!model) return [];
  return Object.keys(model.ics).sort().flatMap(id => {
    const ic = model.ics[id];
    if (!ic.metrics[metricId]) return [];
    return [{id: id, lead: ic.lead, failed: ic.failed, metrics: ic.metrics}];
  });
}
function modelsWith(metricId) {
  return selectedModels().filter(name => icsFor(name, metricId).length);
}
function sharedIds(names, metricId) {
  const sets = names.map(name => new Set(icsFor(name, metricId).map(ic => ic.id)));
  if (!sets.length) return [];
  return [...sets[0]].filter(id => sets.every(set => set.has(id))).sort();
}
function chosenIcs(name, metricId) {
  const all = icsFor(name, metricId);
  if (icSelect.value !== "all") return all.filter(ic => ic.id === icSelect.value);
  if (!commonBox.checked) return all;
  const ids = new Set(sharedIds(modelsWith(metricId), metricId));
  return all.filter(ic => ids.has(ic.id));
}
function currentMetric() {
  return DATA.metrics.find(item => item.id === metricSelect.value) || DATA.metrics[0];
}
function eraColour() {
  return document.documentElement.dataset.theme === "dark" ? "#d5d8e0" : "#3a3a3a";
}
function cssColours() {
  const style = getComputedStyle(document.documentElement);
  const pick = name => style.getPropertyValue(name).trim();
  return {
    ink: pick("--ink"), muted: pick("--muted"), grid: pick("--grid"), frame: pick("--frame"),
    panel: pick("--panel"), bg: pick("--bg"), zero: pick("--zero"),
  };
}
function statusText(name) {
  const metric = currentMetric();
  const have = icsFor(name, metric.id);
  const box = modelRow.querySelector('input[data-model="' + name + '"]');
  if (!box.checked) return "hidden";
  if (!have.length) return "no score";
  if (icSelect.value !== "all") return have.some(ic => ic.id === icSelect.value) ? "1 date" : "missing this date";
  if (commonBox.checked) {
    const ids = new Set(sharedIds(modelsWith(metric.id), metric.id));
    return have.filter(ic => ids.has(ic.id)).length + " shared";
  }
  return have.length + (have.length === 1 ? " date" : " dates");
}
function updateChips() {
  modelRow.querySelectorAll("label").forEach(label => {
    const name = label.querySelector("input").dataset.model;
    label.querySelector(".status").textContent = statusText(name);
  });
  const metric = currentMetric();
  const drift = metric.id !== "layer_share" && viewSelect.value === "drift";
  viewSelect.disabled = metric.id === "layer_share";
  viewSelect.title = viewSelect.disabled ? "Layer share is a profile at the last finite lead." : "";
  overlayBox.disabled = drift;
  overlayBox.parentElement.title = drift
    ? "Drift is one bar chart for every selected model."
    : "One pair of axes. Uncheck for a panel per model, each with its own y-scale.";
  commonBox.disabled = icSelect.value !== "all";
  const names = modelsWith(metric.id);
  let count = "";
  if (icSelect.value === "all" && commonBox.checked && names.length) {
    count = " (" + sharedIds(names, metric.id).length + ")";
  }
  document.getElementById("common-count").textContent = count;
}
function collectLine(name, ics, key) {
  const series = aggregateCurves(ics, key);
  return {
    name: name,
    colour: DATA.models[name].colour,
    nIc: ics.length,
    nFailed: ics.filter(ic => ic.failed != null).length,
    failedHour: ics.length === 1 && ics[0].failed != null ? Number(ics[0].failed) : null,
    lead: series.lead,
    mean: series.mean,
    era: series.era,
    spread: series.spread,
    anomaly: series.anomaly,
    anomalySpread: series.anomalySpread,
    n: series.n,
  };
}
function sampleSentence(lines, metric) {
  if (icSelect.value !== "all") {
    return lines.length
      ? "Initial condition " + formatIc(icSelect.value) + "."
      : "No score for this initial condition.";
  }
  if (!lines.length) {
    if (commonBox.checked && modelsWith(metric.id).length) return "No initial condition is shared by every selected model.";
    return "No scores for this metric.";
  }
  if (commonBox.checked) {
    const n = lines[0].nIc;
    const available = modelsWith(metric.id).map(name => icsFor(name, metric.id).length);
    const lo = Math.min(...available);
    const hi = Math.max(...available);
    let text = "Mean over " + n + " shared initial conditions.";
    if (lo !== hi || lo !== n) text += " Models with this score have " + lo + "–" + hi + " dates on disk.";
    return text;
  }
  const counts = lines.map(line => line.nIc);
  const lo = Math.min(...counts);
  const hi = Math.max(...counts);
  return lo === hi
    ? "Mean over " + lo + " initial conditions, each model on its own dates."
    : "Mean over each model's own dates (" + lo + "–" + hi + ").";
}
function medianStep(lines) {
  const diffs = [];
  lines.forEach(line => {
    for (let i = 1; i < line.lead.length; i++) diffs.push(line.lead[i] - line.lead[i - 1]);
  });
  if (!diffs.length) return null;
  diffs.sort((a, b) => a - b);
  return diffs[Math.floor(diffs.length / 2)];
}
function nDrops(line) {
  const counts = line.n.filter(count => count > 0);
  return counts.length > 0 && Math.min(...counts) !== Math.max(...counts);
}
function lineValues(line, view) {
  const center = view === "anomaly" ? line.anomaly : line.mean;
  const spread = view === "anomaly" ? line.anomalySpread : line.spread;
  const values = [];
  for (let i = 0; i < center.length; i++) {
    if (Number.isFinite(center[i])) values.push(center[i]);
    if (Number.isFinite(center[i]) && Number.isFinite(spread[i])) {
      values.push(center[i] - spread[i], center[i] + spread[i]);
    }
  }
  if (view === "absolute") line.era.forEach(value => { if (Number.isFinite(value)) values.push(value); });
  return values;
}
function maxHourOf(lines, extra) {
  let maxHour = 0;
  lines.forEach(line => line.lead.forEach(hour => { if (hour > maxHour) maxHour = hour; }));
  (extra || []).forEach(line => line.lead.forEach(hour => { if (hour > maxHour) maxHour = hour; }));
  return maxHour;
}
function ownEra(line) {
  return [{name: "ERA5", colour: eraColour(), lead: line.lead, value: line.era}];
}
function bundledEra(lines) {
  if (erasAgree(lines)) {
    const maps = lines.map(line => {
      const map = new Map();
      line.lead.forEach((hour, index) => {
        if (Number.isFinite(line.era[index])) map.set(hour, line.era[index]);
      });
      return map;
    });
    const hours = [...new Set(maps.flatMap(map => [...map.keys()]))].sort((a, b) => a - b);
    return [{
      name: "ERA5",
      colour: eraColour(),
      lead: hours,
      value: hours.map(hour => avg(maps.map(map => map.get(hour)).filter(value => value !== undefined))),
    }];
  }
  return lines.map(line => ({name: "ERA5 · " + line.name, colour: line.colour, lead: line.lead, value: line.era}));
}
function buildScalar(metric, view) {
  const lines = modelsWith(metric.id)
    .map(name => collectLine(name, chosenIcs(name, metric.id), metric.id))
    .filter(line => line.nIc);
  const table = lines.map(line => {
    const sample = fullSample(line);
    return {
      name: line.name,
      colour: line.colour,
      nIc: line.nIc,
      nFailed: line.nFailed,
      slope: slopePerDay(sample.hours, sample.values),
      steady: windowMean(sample.hours, sample.values, 30),
    };
  });
  const blown = lines.reduce((sum, line) => sum + line.nFailed, 0);
  const pieces = [];
  if (view === "drift") pieces.push("Drift of " + metric.name + ", per day.");
  else if (view === "anomaly") pieces.push("Anomaly of " + metric.name + ".");
  else pieces.push(metric.name + ".");
  pieces.push(sampleSentence(lines, metric));
  if (view !== "drift") {
    pieces.push(icSelect.value === "all"
      ? "Band: standard deviation across initial conditions."
      : "Band: standard error across members, when a date has at least two.");
  }
  let eraLines = [];
  let collapsed = false;
  if (view === "absolute" && lines.length) {
    if (overlayBox.checked) {
      collapsed = erasAgree(lines);
      eraLines = bundledEra(lines);
      pieces.push(collapsed
        ? "ERA5 is one dashed line: the selected curves agree."
        : "Each dashed line is ERA5 on that model's grid and levels.");
      if (icSelect.value === "all" && !commonBox.checked) pieces.push("Date sets differ, so those averages can differ too.");
    } else {
      pieces.push("The dashed line is ERA5 on that model's grid and levels.");
      pieces.push("Each panel has its own y-scale.");
    }
  }
  if (view === "anomaly" && !overlayBox.checked && lines.length) pieces.push("Each panel has its own y-scale.");
  if (lines.some(nDrops)) pieces.push("The number of dates in the mean falls along the lead time.");
  if (blown) pieces.push(blown === 1 ? "1 run blew up." : blown + " runs blew up.");
  const step = medianStep(lines);
  if (step) pieces.push("Step " + step + " h.");
  const maxHour = maxHourOf(lines, eraLines);
  let panels;
  if (!lines.length) {
    panels = [{kind: "empty", height: 280, message: "Nothing to draw for this selection."}];
  } else if (view === "drift") {
    const slopes = table.map(row => row.slope);
    const range = yRange(slopes, robustBox.checked, true);
    if (range.clipped) pieces.push("The y-scale omits extreme values.");
    panels = [{kind: "drift", height: 400, rows: table, unit: metric.unit, range: range, padTop: 16, padB: 48}];
  } else if (overlayBox.checked) {
    const values = [];
    lines.forEach(line => lineValues(line, view).forEach(value => values.push(value)));
    const range = yRange(values, robustBox.checked, false);
    if (range.clipped) pieces.push("The y-scale omits extreme values.");
    panels = [{
      kind: "line", height: 460, lines: lines, eraLines: view === "absolute" ? eraLines : [],
      view: view, unit: metric.unit, range: range, maxHour: maxHour, padTop: 16, padB: 52, showZero: view === "anomaly",
    }];
  } else {
    let anyClip = false;
    panels = lines.map(line => {
      const range = yRange(lineValues(line, view), robustBox.checked, false);
      anyClip = anyClip || range.clipped;
      return {
        kind: "line", height: 280, lines: [line],
        eraLines: view === "absolute" ? ownEra(line) : [],
        view: view, unit: metric.unit, range: range, maxHour: maxHour, padTop: 28, padB: 48,
        showZero: view === "anomaly", title: line.name,
      };
    });
    if (anyClip) pieces.push("The y-scale omits extreme values.");
  }
  if (view === "anomaly" && lines.length) {
    const showsZero = panels.some(panel => panel.range && panel.range.lo < 0 && panel.range.hi > 0);
    pieces.push(showsZero ? "The grey dashed line is zero, which is ERA5." : "Zero is ERA5 and sits outside this y-range.");
  }
  const legendItems = lines.map(line => ({label: line.name, colour: line.colour, dashed: false}));
  if (view === "absolute" && overlayBox.checked) {
    eraLines.forEach(line => legendItems.push({label: line.name, colour: line.colour, dashed: true}));
  } else if (view === "absolute" && lines.length) {
    legendItems.push({label: "ERA5", colour: eraColour(), dashed: true});
  }
  return {panels: panels, legend: legendItems, table: table, unit: metric.unit, subtitle: pieces.join(" ")};
}
function shareSeries(name, ics) {
  const model = meanShare(ics, "model");
  const era = meanShare(ics, "era");
  const toMap = share => {
    const map = new Map();
    if (!share) return map;
    share.layers.forEach((layer, index) => map.set(layer, share.share[index]));
    return map;
  };
  return {
    name: name,
    colour: DATA.models[name].colour,
    nIc: ics.length,
    layers: model ? model.layers : [],
    model: toMap(model),
    era: toMap(era),
  };
}
function buildLayers(metric) {
  const series = modelsWith(metric.id)
    .map(name => shareSeries(name, chosenIcs(name, metric.id)))
    .filter(item => item.layers.length);
  const fakeLines = series.map(item => ({nIc: item.nIc}));
  const pieces = [
    "Share of D² at the last finite lead.",
    "Solid bars are the model, pale bars are ERA5 on that model's grid.",
    sampleSentence(fakeLines, metric),
    "The absolute, anomaly, and drift views do not apply to this profile.",
  ];
  let panels;
  if (!series.length) panels = [{kind: "empty", height: 280, message: "Nothing to draw for this selection."}];
  else if (overlayBox.checked) panels = [{kind: "layers", height: 480, series: series, padTop: 16, padB: 88}];
  else {
    panels = series.map(item => ({kind: "layers", height: 340, series: [item], padTop: 28, padB: 88, title: item.name}));
    pieces.push("Each panel has its own layer order.");
  }
  const legendItems = series.map(item => ({label: item.name, colour: item.colour, dashed: false}));
  if (series.length) legendItems.push({label: "ERA5 (pale)", colour: eraColour(), dashed: false});
  return {panels: panels, legend: legendItems, table: [], unit: metric.unit, subtitle: pieces.join(" ")};
}
function scales(plot, range, maxHour) {
  const xPad = maxHour > 0 ? maxHour * 0.02 : 1;
  const x0 = -xPad;
  const x1 = maxHour + xPad;
  const ySpan = range.hi - range.lo || 1;
  return {
    sx: hour => plot.x + (hour - x0) / (x1 - x0) * plot.w,
    sy: value => plot.y + (range.hi - value) / ySpan * plot.h,
  };
}
function plotBox(box, padTop, padB) {
  return {
    x: box.left + 124,
    y: box.top + padTop,
    w: Math.max(10, box.width - 124 - 18),
    h: Math.max(10, box.height - padTop - padB),
  };
}
function drawFrame(colors, plot, unit) {
  ctx.fillStyle = colors.panel;
  ctx.fillRect(plot.x, plot.y, plot.w, plot.h);
  ctx.strokeStyle = colors.frame;
  ctx.lineWidth = 1;
  ctx.strokeRect(plot.x + 0.5, plot.y + 0.5, plot.w, plot.h);
  ctx.save();
  ctx.translate(16, plot.y + plot.h / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillStyle = colors.muted;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(unit, 0, 0);
  ctx.restore();
}
function drawYAxis(colors, plot, range) {
  const ticks = niceTicks(range.lo, range.hi);
  ctx.font = "12px system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ticks.ticks.forEach(value => {
    const y = plot.y + (range.hi - value) / (range.hi - range.lo || 1) * plot.h;
    if (y < plot.y - 1 || y > plot.y + plot.h + 1) return;
    ctx.strokeStyle = colors.grid;
    ctx.beginPath();
    ctx.moveTo(plot.x, y);
    ctx.lineTo(plot.x + plot.w, y);
    ctx.stroke();
    ctx.fillStyle = colors.muted;
    ctx.fillText(formatTick(value, ticks.step), plot.x - 8, y);
  });
}
function drawXAxis(colors, plot, maxHour, sx) {
  const ticks = dayTicks(maxHour);
  ctx.textBaseline = "top";
  ctx.font = "12px system-ui, sans-serif";
  let lastLabel = -1e9;
  ticks.forEach(tick => {
    const x = sx(tick.hour);
    if (x < plot.x - 1 || x > plot.x + plot.w + 1) return;
    ctx.strokeStyle = tick.major ? colors.grid : colors.line;
    ctx.beginPath();
    if (tick.major) {
      ctx.moveTo(x, plot.y);
      ctx.lineTo(x, plot.y + plot.h);
    } else {
      ctx.moveTo(x, plot.y + plot.h);
      ctx.lineTo(x, plot.y + plot.h + 5);
    }
    ctx.stroke();
    if (!tick.major) return;
    if (x - lastLabel < 42 && tick.hour !== 0 && tick.hour !== maxHour) return;
    lastLabel = x;
    ctx.fillStyle = colors.muted;
    if (tick.hour <= 0) ctx.textAlign = "left";
    else if (x > plot.x + plot.w - 28) ctx.textAlign = "right";
    else ctx.textAlign = "center";
    ctx.fillText(formatDay(tick.hour), x, plot.y + plot.h + 8);
  });
  ctx.textAlign = "center";
  ctx.fillText("Lead time (days)", plot.x + plot.w / 2, plot.y + plot.h + 26);
}
function traceBand(plot, sx, sy, hours, center, spread) {
  const segments = [];
  let current = [];
  const flush = () => { if (current.length > 1) segments.push(current); current = []; };
  hours.forEach((hour, index) => {
    if (!Number.isFinite(center[index]) || !Number.isFinite(spread[index])) { flush(); return; }
    current.push({x: sx(hour), hi: sy(center[index] + spread[index]), lo: sy(center[index] - spread[index])});
  });
  flush();
  segments.forEach(segment => {
    ctx.beginPath();
    segment.forEach((point, index) => index ? ctx.lineTo(point.x, point.hi) : ctx.moveTo(point.x, point.hi));
    for (let i = segment.length - 1; i >= 0; i--) ctx.lineTo(segment[i].x, segment[i].lo);
    ctx.closePath();
    ctx.fill();
  });
}
function traceLine(sx, sy, hours, values) {
  ctx.beginPath();
  let open = false;
  hours.forEach((hour, index) => {
    if (!Number.isFinite(values[index])) { open = false; return; }
    const x = sx(hour);
    const y = sy(values[index]);
    if (!open) { ctx.moveTo(x, y); open = true; }
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
}
function drawCross(x, y, colour) {
  ctx.save();
  ctx.strokeStyle = colour;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(x - 4, y - 4); ctx.lineTo(x + 4, y + 4);
  ctx.moveTo(x + 4, y - 4); ctx.lineTo(x - 4, y + 4);
  ctx.stroke();
  ctx.restore();
}
function rememberHover(x, y, plot, text) {
  if (x < plot.x - 8 || x > plot.x + plot.w + 8) return;
  if (y < plot.y - 20 || y > plot.y + plot.h + 20) return;
  hoverPoints.push({x: x, y: y, text: text});
}
function drawLines(colors, box, panel) {
  const plot = plotBox(box, panel.padTop, panel.padB);
  if (panel.title) {
    ctx.fillStyle = panel.lines[0].colour;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.font = "13px system-ui, sans-serif";
    ctx.fillText(panel.title, plot.x, box.top + 4);
  }
  drawFrame(colors, plot, panel.unit);
  const range = panel.range;
  const sc = scales(plot, range, panel.maxHour);
  drawYAxis(colors, plot, range);
  drawXAxis(colors, plot, panel.maxHour, sc.sx);
  if (range.lo < 0 && range.hi > 0) {
    ctx.save();
    ctx.strokeStyle = colors.zero;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    const y = sc.sy(0);
    ctx.moveTo(plot.x, y);
    ctx.lineTo(plot.x + plot.w, y);
    ctx.stroke();
    ctx.restore();
  }
  ctx.save();
  ctx.beginPath();
  ctx.rect(plot.x, plot.y, plot.w, plot.h);
  ctx.clip();
  panel.lines.forEach(line => {
    const center = panel.view === "anomaly" ? line.anomaly : line.mean;
    const spread = panel.view === "anomaly" ? line.anomalySpread : line.spread;
    ctx.globalAlpha = 0.18;
    ctx.fillStyle = line.colour;
    traceBand(plot, sc.sx, sc.sy, line.lead, center, spread);
    ctx.globalAlpha = 1;
  });
  panel.eraLines.forEach(line => {
    ctx.strokeStyle = line.colour;
    ctx.lineWidth = 1.75;
    ctx.setLineDash([6, 4]);
    traceLine(sc.sx, sc.sy, line.lead, line.value);
    ctx.setLineDash([]);
  });
  panel.lines.forEach(line => {
    const center = panel.view === "anomaly" ? line.anomaly : line.mean;
    const spread = panel.view === "anomaly" ? line.anomalySpread : line.spread;
    ctx.strokeStyle = line.colour;
    ctx.lineWidth = 2;
    ctx.setLineDash([]);
    traceLine(sc.sx, sc.sy, line.lead, center);
    line.lead.forEach((hour, index) => {
      if (!Number.isFinite(center[index])) return;
      const spreadText = Number.isFinite(spread[index]) ? " ± " + formatNum(spread[index]) : "";
      const count = line.n[index] ? " · " + line.n[index] + (line.n[index] === 1 ? " date" : " dates") : "";
      rememberHover(sc.sx(hour), sc.sy(center[index]), plot, line.name + " · " + leadLabel(hour) + " · " + formatNum(center[index]) + " " + panel.unit + spreadText + count);
    });
    if (line.failedHour != null && Number.isFinite(line.failedHour)) {
      let y = plot.y + 12;
      for (let i = center.length - 1; i >= 0; i--) {
        if (Number.isFinite(center[i])) { y = sc.sy(center[i]); break; }
      }
      y = Math.min(plot.y + plot.h - 6, Math.max(plot.y + 6, y));
      drawCross(sc.sx(line.failedHour), y, line.colour);
    }
  });
  ctx.restore();
}
function drawDrift(colors, box, panel) {
  const plot = plotBox(box, panel.padTop, panel.padB);
  drawFrame(colors, plot, panel.unit + " / day");
  drawYAxis(colors, plot, panel.range);
  const sc = scales(plot, panel.range, 0);
  if (panel.range.lo < 0 && panel.range.hi > 0) {
    ctx.strokeStyle = colors.zero;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(plot.x, sc.sy(0));
    ctx.lineTo(plot.x + plot.w, sc.sy(0));
    ctx.stroke();
    ctx.setLineDash([]);
  }
  const slot = plot.w / Math.max(panel.rows.length, 1);
  const barW = Math.min(46, slot * 0.45);
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  ctx.font = "12px system-ui, sans-serif";
  panel.rows.forEach((row, index) => {
    const x = plot.x + slot * (index + 0.5);
    ctx.fillStyle = colors.muted;
    ctx.fillText(row.name, x, plot.y + plot.h + 10);
    if (!Number.isFinite(row.slope)) return;
    const y0 = sc.sy(0);
    const y1 = sc.sy(row.slope);
    ctx.fillStyle = row.colour;
    ctx.fillRect(x - barW / 2, Math.min(y0, y1), barW, Math.max(1, Math.abs(y1 - y0)));
    rememberHover(x, y1, plot, row.name + " · " + formatNum(row.slope) + " " + panel.unit + " / day");
  });
  ctx.textAlign = "center";
  ctx.fillStyle = colors.muted;
  ctx.fillText("Model", plot.x + plot.w / 2, plot.y + plot.h + 28);
}
function drawLayerPanel(colors, box, panel) {
  const plot = plotBox(box, panel.padTop, panel.padB);
  if (panel.title) {
    ctx.fillStyle = panel.series[0].colour;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.font = "13px system-ui, sans-serif";
    ctx.fillText(panel.title, plot.x, box.top + 4);
  }
  const layers = [];
  panel.series.forEach(item => item.layers.forEach(layer => { if (!layers.includes(layer)) layers.push(layer); }));
  drawFrame(colors, plot, "fraction");
  const range = {lo: 0, hi: 1};
  drawYAxis(colors, plot, range);
  if (!layers.length) return;
  const groupW = plot.w / layers.length;
  const slots = Math.max(panel.series.length * 2, 1);
  const barW = Math.min(16, Math.max(3, (groupW - 10) / slots));
  const sy = value => plot.y + (1 - value) * plot.h;
  ctx.textBaseline = "top";
  ctx.font = "12px system-ui, sans-serif";
  layers.forEach((layer, layerIndex) => {
    const origin = plot.x + layerIndex * groupW + (groupW - slots * barW) / 2;
    panel.series.forEach((item, modelIndex) => {
      const era = item.era.get(layer);
      const model = item.model.get(layer);
      const x0 = origin + modelIndex * 2 * barW;
      if (Number.isFinite(era)) {
        ctx.globalAlpha = 0.35;
        ctx.fillStyle = item.colour;
        ctx.fillRect(x0, sy(era), barW - 1, Math.max(0, plot.y + plot.h - sy(era)));
        ctx.globalAlpha = 1;
        rememberHover(x0 + barW / 2, sy(era), plot, item.name + " ERA5 · " + layer + " · " + formatNum(era));
      }
      if (Number.isFinite(model)) {
        ctx.fillStyle = item.colour;
        ctx.fillRect(x0 + barW, sy(model), barW - 1, Math.max(0, plot.y + plot.h - sy(model)));
        rememberHover(x0 + barW * 1.5, sy(model), plot, item.name + " · " + layer + " · " + formatNum(model));
      }
    });
    ctx.save();
    ctx.translate(plot.x + (layerIndex + 0.5) * groupW, plot.y + plot.h + 8);
    ctx.rotate(Math.PI / 5);
    ctx.fillStyle = colors.muted;
    ctx.textAlign = "left";
    ctx.fillText(layer, 0, 0);
    ctx.restore();
  });
}
function paint(built) {
  hoverPoints = [];
  const cssH = built.panels.reduce((sum, panel) => sum + panel.height, 0) || 280;
  canvas.style.width = "100%";
  canvas.style.height = cssH + "px";
  const cssW = Math.round(canvas.clientWidth) || 800;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(cssW * dpr);
  canvas.height = Math.round(cssH * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const colors = cssColours();
  ctx.fillStyle = colors.bg;
  ctx.fillRect(0, 0, cssW, cssH);
  ctx.font = "12px system-ui, sans-serif";
  let top = 0;
  built.panels.forEach(panel => {
    const box = {left: 0, top: top, width: cssW, height: panel.height};
    if (panel.kind === "line") drawLines(colors, box, panel);
    else if (panel.kind === "drift") drawDrift(colors, box, panel);
    else if (panel.kind === "layers") drawLayerPanel(colors, box, panel);
    else {
      ctx.fillStyle = colors.muted;
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.fillText(panel.message, 24, top + 24);
    }
    top += panel.height;
  });
  widthSeen = stage.clientWidth;
}
function renderLegend(items) {
  legend.replaceChildren();
  items.forEach(item => {
    const li = document.createElement("li");
    const swatch = document.createElement("span");
    swatch.className = "swatch" + (item.dashed ? " dashed" : "");
    swatch.style.background = item.colour;
    swatch.style.borderTopColor = item.colour;
    li.append(swatch, document.createTextNode(" " + item.label));
    legend.appendChild(li);
  });
}
function renderTable(rows, unit) {
  summary.replaceChildren();
  if (!rows.length) { summary.hidden = true; return; }
  summary.hidden = false;
  const caption = document.createElement("caption");
  caption.textContent = "Drift is the slope of model minus ERA5, per day, fit on leads where every date in the mean is still present. The mean is that anomaly over the last 30 days, or the whole series when it is shorter.";
  const head = document.createElement("tr");
  ["Model", "Dates", "Blew up", "Slope (" + unit + " / day)", "Anomaly mean"].forEach(text => {
    const cell = document.createElement("th");
    cell.textContent = text;
    head.appendChild(cell);
  });
  const thead = document.createElement("thead");
  thead.appendChild(head);
  const body = document.createElement("tbody");
  rows.forEach(row => {
    const tr = document.createElement("tr");
    const model = document.createElement("td");
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.style.background = row.colour;
    model.append(dot, document.createTextNode(" " + row.name));
    const dates = document.createElement("td");
    dates.textContent = String(row.nIc);
    const failed = document.createElement("td");
    failed.textContent = String(row.nFailed);
    const slope = document.createElement("td");
    slope.textContent = formatNum(row.slope);
    const steady = document.createElement("td");
    steady.textContent = formatNum(row.steady);
    tr.append(model, dates, failed, slope, steady);
    body.appendChild(tr);
  });
  summary.append(caption, thead, body);
}
function draw() {
  updateChips();
  const metric = currentMetric();
  const built = metric.id === "layer_share" ? buildLayers(metric) : buildScalar(metric, viewSelect.value);
  paint(built);
  renderLegend(built.legend);
  renderTable(built.table, built.unit);
  subtitle.textContent = built.subtitle;
  canvas.setAttribute("aria-label", built.subtitle);
}
function boot() {
  const off = new Set((recall("off") || "").split(",").filter(Boolean));
  DATA.metrics.forEach(item => {
    const option = document.createElement("option");
    option.value = item.id;
    option.textContent = item.label;
    metricSelect.appendChild(option);
  });
  const seen = new Set();
  Object.values(DATA.models).forEach(model => Object.keys(model.ics).forEach(id => seen.add(id)));
  const all = document.createElement("option");
  all.value = "all";
  all.textContent = "mean over initial conditions";
  icSelect.appendChild(all);
  [...seen].sort().forEach(id => {
    const option = document.createElement("option");
    option.value = id;
    option.textContent = formatIc(id);
    icSelect.appendChild(option);
  });
  orderedModels().forEach(name => {
    const label = document.createElement("label");
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = !off.has(name);
    box.dataset.model = name;
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.style.background = DATA.models[name].colour;
    const status = document.createElement("span");
    status.className = "status";
    label.append(box, dot, document.createTextNode(name), status);
    box.addEventListener("change", () => {
      const hidden = [...modelRow.querySelectorAll("input")].filter(item => !item.checked).map(item => item.dataset.model);
      remember("off", hidden.join(","));
      draw();
    });
    modelRow.appendChild(label);
  });
  const savedMetric = recall("metric");
  if (savedMetric && DATA.metrics.some(item => item.id === savedMetric)) metricSelect.value = savedMetric;
  const savedView = recall("view");
  if (savedView) viewSelect.value = savedView;
  const savedIc = recall("ic");
  if (savedIc && [...icSelect.options].some(option => option.value === savedIc)) icSelect.value = savedIc;
  if (recall("overlay") === "0") overlayBox.checked = false;
  if (recall("common") === "0") commonBox.checked = false;
  if (recall("robust") === "0") robustBox.checked = false;
  const applyTheme = theme => {
    document.documentElement.dataset.theme = theme;
    themeButton.textContent = theme === "dark" ? "Light mode" : "Dark mode";
    themeButton.setAttribute("aria-pressed", theme === "dark" ? "true" : "false");
  };
  applyTheme(document.documentElement.dataset.theme || "light");
  themeButton.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    applyTheme(next);
    try { localStorage.setItem("physmetrics-theme", next); } catch (error) { /* ignore */ }
    draw();
  });
  [metricSelect, viewSelect, icSelect, overlayBox, commonBox, robustBox].forEach(node => {
    node.addEventListener("change", () => {
      if (node === metricSelect) remember("metric", metricSelect.value);
      if (node === viewSelect) remember("view", viewSelect.value);
      if (node === icSelect) remember("ic", icSelect.value);
      if (node === overlayBox) remember("overlay", overlayBox.checked ? "1" : "0");
      if (node === commonBox) remember("common", commonBox.checked ? "1" : "0");
      if (node === robustBox) remember("robust", robustBox.checked ? "1" : "0");
      draw();
    });
  });
  canvas.addEventListener("mousemove", event => {
    const rect = canvas.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    let best = null;
    let bestDistance = 12;
    hoverPoints.forEach(point => {
      const distance = Math.hypot(point.x - x, point.y - y);
      if (distance < bestDistance) { best = point; bestDistance = distance; }
    });
    tip.hidden = !best;
    if (!best) return;
    let left = x + 14;
    if (left > rect.width - 200) left = Math.max(8, x - 200);
    tip.style.left = left + "px";
    tip.style.top = Math.max(8, y - 36) + "px";
    tip.textContent = best.text;
  });
  canvas.addEventListener("mouseleave", () => { tip.hidden = true; });
  draw();
  widthSeen = stage.clientWidth;
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(() => {
      if (stage.clientWidth === widthSeen) return;
      draw();
    }).observe(stage);
  }
}
boot();
</script>
</main>
</body>
</html>
"""
