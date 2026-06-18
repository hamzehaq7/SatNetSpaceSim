const form = document.getElementById("params");
const RE_KM = window.RE_EARTH / 1000;

const PLOT_LAYOUT = {
  paper_bgcolor: "rgba(0,0,0,0)",
  plot_bgcolor: "rgba(0,0,0,0)",
  font: { color: "#e6ecf7", family: "Inter, sans-serif", size: 11 },
  margin: { l: 50, r: 20, t: 40, b: 45 },
};

function fmt(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  const abs = Math.abs(value);
  if (abs !== 0 && (abs < 1e-3 || abs >= 1e6)) return value.toExponential(digits);
  return value.toLocaleString(undefined, { maximumFractionDigits: digits });
}

function payloadFromForm() {
  const data = {};
  new FormData(form).forEach((value, key) => {
    data[key] = key === "modulation" ? value : value;
  });
  return data;
}

function renderMetrics(r) {
  document.getElementById("m-distance").textContent = `${fmt(r.distance_km)} km`;
  document.getElementById("m-fsl").textContent = `${fmt(r.free_space_loss_db)} dB`;
  document.getElementById("m-total").textContent = `${fmt(r.total_loss_db)} dB`;
  document.getElementById("m-snr").textContent = `${fmt(r.snr_db)} dB`;
  document.getElementById("m-lambda").textContent = `${fmt(r.wavelength_m, 3)} m`;
  const label = `BER (${r.modulation.toUpperCase()}-${r.m_order})`;
  document.getElementById("m-ber-label").textContent = label;
  document.getElementById("m-ber").textContent = fmt(r.ber, 3);
}

function sphere(radius, color, opacity) {
  const n = 30;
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

function renderOrbit(lat, lon, heightKm) {
  const orbitR = RE_KM + heightKm;
  const latR = (lat * Math.PI) / 180;
  const lonR = (lon * Math.PI) / 180;
  const sat = {
    type: "scatter3d", mode: "markers+text",
    x: [orbitR * Math.cos(latR) * Math.cos(lonR)],
    y: [orbitR * Math.cos(latR) * Math.sin(lonR)],
    z: [orbitR * Math.sin(latR)],
    marker: { size: 6, color: "#36d399" },
    text: ["Satellite"], textposition: "top center",
    textfont: { color: "#36d399" }, hoverinfo: "text",
  };
  Plotly.react("orbit-plot", [sphere(RE_KM, "#1f6feb", 0.35), sat], {
    ...PLOT_LAYOUT,
    title: { text: "Satellite Position", font: { size: 13 } },
    scene: {
      xaxis: { visible: false }, yaxis: { visible: false }, zaxis: { visible: false },
      bgcolor: "rgba(0,0,0,0)", aspectmode: "data",
    },
  }, { responsive: true, displayModeBar: false });
}

function renderSnrSweep(sweep, elevation) {
  const curve = {
    x: sweep.elevation_deg, y: sweep.snr_db, type: "scatter", mode: "lines",
    line: { color: "#4aa8ff", width: 3 }, name: "SNR",
  };
  const marker = {
    x: [Number(elevation)],
    y: [sweep.snr_db[sweep.elevation_deg.indexOf(Math.round(elevation))] ?? null],
    type: "scatter", mode: "markers", marker: { color: "#36d399", size: 10 },
    name: "Current",
  };
  Plotly.react("snr-plot", [curve, marker], {
    ...PLOT_LAYOUT,
    title: { text: "SNR vs. Elevation Angle", font: { size: 13 } },
    xaxis: { title: "Elevation (°)", gridcolor: "#243353", zeroline: false },
    yaxis: { title: "SNR (dB)", gridcolor: "#243353", zeroline: false },
    showlegend: false,
  }, { responsive: true, displayModeBar: false });
}

async function calculate(event) {
  if (event) event.preventDefault();
  const data = payloadFromForm();
  const res = await fetch("/api/calculate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  if (!res.ok) {
    console.error("Calculation failed", await res.text());
    return;
  }
  const result = await res.json();
  renderMetrics(result);
  renderOrbit(Number(data.latitude), Number(data.longitude), Number(data.height_km));
  renderSnrSweep(result.sweep, Number(data.elevation_deg));
}

form.addEventListener("submit", calculate);
calculate();
