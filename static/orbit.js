const RE_KM = window.RE_EARTH / 1000;

const tabs = document.querySelectorAll(".tab");
const keplerForm = document.getElementById("kepler-form");
const tleForm = document.getElementById("tle-form");
const slider = document.getElementById("time-slider");
const errorMsg = document.getElementById("orbit-error");

let mode = "keplerian";
let orbitData = null; // last propagation response

const PLOT_FONT = { color: "#e6ecf7", family: "Inter, sans-serif", size: 11 };

tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    tabs.forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    mode = tab.dataset.mode;
    keplerForm.hidden = mode !== "keplerian";
    tleForm.hidden = mode !== "tle";
  });
});

function formData(form) {
  const data = {};
  new FormData(form).forEach((v, k) => (data[k] = v));
  return data;
}

function fmtTime(seconds) {
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return `t = ${m}:${String(s).padStart(2, "0")}`;
}

// Build a lat/lon/alt point -> ECEF (km) for the 3D globe.
function geoToXYZ(lat, lon, altKm) {
  const r = RE_KM + altKm;
  const latR = (lat * Math.PI) / 180;
  const lonR = (lon * Math.PI) / 180;
  return [
    r * Math.cos(latR) * Math.cos(lonR),
    r * Math.cos(latR) * Math.sin(lonR),
    r * Math.sin(latR),
  ];
}

function sphere(radius, color, opacity) {
  const n = 40;
  const u = Array.from({ length: n }, (_, i) => (i / (n - 1)) * 2 * Math.PI);
  const v = Array.from({ length: n }, (_, i) => (i / (n - 1)) * Math.PI);
  const x = [], y = [], z = [];
  for (let i = 0; i < n; i++) {
    x.push([]); y.push([]); z.push([]);
    for (let j = 0; j < n; j++) {
      x[i].push(radius * Math.cos(u[i]) * Math.sin(v[j]));
      y[i].push(radius * Math.sin(u[i]) * Math.sin(v[j]));
      z[i].push(radius * Math.cos(v[j]));
    }
  }
  return {
    type: "surface", x, y, z, showscale: false, opacity,
    colorscale: [[0, color], [1, color]], hoverinfo: "skip",
  };
}

function renderGlobe(data, idx) {
  const xyz = data.latitude_deg.map((lat, i) =>
    geoToXYZ(lat, data.longitude_deg[i], data.altitude_km[i])
  );
  const orbit = {
    type: "scatter3d", mode: "lines",
    x: xyz.map((p) => p[0]), y: xyz.map((p) => p[1]), z: xyz.map((p) => p[2]),
    line: { color: "#4aa8ff", width: 4 }, name: "Orbit", hoverinfo: "skip",
  };
  const cur = geoToXYZ(
    data.latitude_deg[idx], data.longitude_deg[idx], data.altitude_km[idx]
  );
  const sat = {
    type: "scatter3d", mode: "markers",
    x: [cur[0]], y: [cur[1]], z: [cur[2]],
    marker: { size: 5, color: "#36d399" }, name: "Satellite", hoverinfo: "skip",
  };
  Plotly.react("globe-plot", [sphere(RE_KM, "#1f6feb", 0.4), orbit, sat], {
    paper_bgcolor: "rgba(0,0,0,0)", font: PLOT_FONT,
    margin: { l: 0, r: 0, t: 30, b: 0 },
    title: { text: "3D Orbit", font: { size: 13 } },
    showlegend: false,
    scene: {
      xaxis: { visible: false }, yaxis: { visible: false }, zaxis: { visible: false },
      bgcolor: "rgba(0,0,0,0)", aspectmode: "data",
    },
  }, { responsive: true, displayModeBar: false });
}

// Split the ground track where it wraps across the antimeridian.
function splitTrack(lon, lat) {
  const segs = [];
  let curLon = [lon[0]], curLat = [lat[0]];
  for (let i = 1; i < lon.length; i++) {
    if (Math.abs(lon[i] - lon[i - 1]) > 180) {
      segs.push({ lon: curLon, lat: curLat });
      curLon = []; curLat = [];
    }
    curLon.push(lon[i]); curLat.push(lat[i]);
  }
  segs.push({ lon: curLon, lat: curLat });
  return segs;
}

function renderGroundTrack(data, idx) {
  const segments = splitTrack(data.longitude_deg, data.latitude_deg);
  const traces = segments.map((seg, i) => ({
    type: "scatter", mode: "lines", x: seg.lon, y: seg.lat,
    line: { color: "#4aa8ff", width: 2 }, hoverinfo: "skip",
    showlegend: false, name: `seg${i}`,
  }));
  traces.push({
    type: "scatter", mode: "markers",
    x: [data.longitude_deg[idx]], y: [data.latitude_deg[idx]],
    marker: { color: "#36d399", size: 10 }, hoverinfo: "skip", showlegend: false,
  });
  Plotly.react("groundtrack-plot", traces, {
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: PLOT_FONT,
    margin: { l: 45, r: 15, t: 30, b: 40 },
    title: { text: "Ground Track", font: { size: 13 } },
    xaxis: { title: "Longitude (°)", range: [-180, 180], gridcolor: "#243353", zeroline: false },
    yaxis: { title: "Latitude (°)", range: [-90, 90], gridcolor: "#243353", zeroline: false },
  }, { responsive: true, displayModeBar: false });
}

function updateMetrics(data, idx) {
  document.getElementById("m-period").textContent =
    `${data.period_min.toFixed(2)} min`;
  document.getElementById("m-samples").textContent = data.seconds.length;
  document.getElementById("m-latlon").textContent =
    `${data.latitude_deg[idx].toFixed(2)}°, ${data.longitude_deg[idx].toFixed(2)}°`;
  document.getElementById("m-alt").textContent =
    `${data.altitude_km[idx].toFixed(1)} km`;
}

function renderAt(idx) {
  if (!orbitData) return;
  renderGlobe(orbitData, idx);
  renderGroundTrack(orbitData, idx);
  updateMetrics(orbitData, idx);
  document.getElementById("time-label").textContent =
    fmtTime(orbitData.seconds[idx]);
}

slider.addEventListener("input", () => renderAt(Number(slider.value)));

async function propagate() {
  errorMsg.hidden = true;
  const payload = { mode, ...formData(mode === "tle" ? tleForm : keplerForm) };
  // Shared propagation fields live outside the mode-specific forms.
  document.querySelectorAll('input[name="orbits"], input[name="step_s"]').forEach((el) => {
    payload[el.name] = el.value;
  });

  const res = await fetch("/api/orbit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const json = await res.json();
  if (!res.ok) {
    errorMsg.textContent = json.error || "Propagation failed.";
    errorMsg.hidden = false;
    return;
  }
  orbitData = json;
  slider.max = json.seconds.length - 1;
  slider.value = 0;
  slider.disabled = false;
  renderAt(0);
}

document.getElementById("propagate-btn").addEventListener("click", propagate);
propagate();
