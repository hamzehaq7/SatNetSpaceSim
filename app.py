"""SatNet SpaceSim web application.

A small Flask app that exposes the link-budget core (``linkbudget.py``) over a
JSON API and serves the interactive web UI. All physics is delegated to the
shared core so nothing is reimplemented here.
"""

from flask import Flask, jsonify, render_template, request

from linkbudget import RE_EARTH, link_budget, sweep_elevation

app = Flask(__name__)


# Default parameters shown when the UI first loads.
DEFAULTS = {
    "latitude": 24.10,
    "longitude": 54.75,
    "height_km": 500.0,
    "frequency_mhz": 1000.0,
    "elevation_deg": 45.0,
    "pt_dbm": 30.0,
    "gt_db": 15.0,
    "gr_db": 20.0,
    "temperature_k": 1000.0,
    "data_rate_bps": 1e6,
    "l_atm_db": 0.0,
    "l_pol_db": 0.0,
    "l_ftx_db": 0.0,
    "l_frx_db": 0.0,
    "l_dtx_db": 0.0,
    "l_drx_db": 0.0,
    "modulation": "psk",
    "m_order": 16,
}

LOSS_KEYS = ("l_atm_db", "l_pol_db", "l_ftx_db", "l_frx_db", "l_dtx_db", "l_drx_db")


def _num(payload, key, default, cast=float):
    """Read a numeric field from the request payload with a fallback."""
    value = payload.get(key, default)
    if value is None or value == "":
        return default
    return cast(value)


@app.route("/")
def index():
    return render_template("index.html", defaults=DEFAULTS, re_earth=RE_EARTH)


@app.route("/api/calculate", methods=["POST"])
def calculate():
    payload = request.get_json(silent=True) or {}

    height_km = _num(payload, "height_km", DEFAULTS["height_km"])
    frequency_mhz = _num(payload, "frequency_mhz", DEFAULTS["frequency_mhz"])
    elevation_deg = _num(payload, "elevation_deg", DEFAULTS["elevation_deg"])
    pt_dbm = _num(payload, "pt_dbm", DEFAULTS["pt_dbm"])
    gt_db = _num(payload, "gt_db", DEFAULTS["gt_db"])
    gr_db = _num(payload, "gr_db", DEFAULTS["gr_db"])
    temperature_k = _num(payload, "temperature_k", DEFAULTS["temperature_k"])
    data_rate_bps = _num(payload, "data_rate_bps", DEFAULTS["data_rate_bps"])
    modulation = str(payload.get("modulation", DEFAULTS["modulation"]))
    m_order = _num(payload, "m_order", DEFAULTS["m_order"], cast=int)

    l_other_db = sum(_num(payload, key, 0.0) for key in LOSS_KEYS)

    height_m = height_km * 1000
    frequency_hz = frequency_mhz * 1e6

    result = link_budget(
        height_m=height_m,
        elevation_deg=elevation_deg,
        frequency_hz=frequency_hz,
        pt_dbm=pt_dbm,
        gt_db=gt_db,
        gr_db=gr_db,
        temperature_k=temperature_k,
        data_rate_bps=data_rate_bps,
        l_other_db=l_other_db,
        modulation=modulation,
        m_order=m_order,
    )

    # SNR sweep vs. elevation for the chart.
    elevations = list(range(5, 91))
    _, _, snr_db_sweep, _ = sweep_elevation(
        height_m=height_m,
        elevation_deg_list=elevations,
        frequency_hz=frequency_hz,
        pt_dbm=pt_dbm,
        gt_db=gt_db,
        gr_db=gr_db,
        temperature_k=temperature_k,
        data_rate_bps=data_rate_bps,
        l_other_db=l_other_db,
    )

    result["l_other_db"] = l_other_db
    result["sweep"] = {"elevation_deg": elevations, "snr_db": snr_db_sweep}
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
