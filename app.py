"""SatNet SpaceSim web application.

A small Flask app that exposes the link-budget core (``linkbudget.py``) and the
orbital propagation core (``orbital.py``) over a JSON API and serves the
interactive web UI. All physics is delegated to the shared cores so nothing is
reimplemented here.
"""

from flask import Flask, jsonify, render_template, request

from linkbudget import RE_EARTH, link_budget, sweep_elevation
from orbital import (
    orbital_period,
    propagate_keplerian,
    propagate_tle,
    samples_to_dict,
    semi_major_axis_from_altitude,
)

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


# Defaults for the orbit propagation page (Starlink-like shell).
ORBIT_DEFAULTS = {
    "altitude_km": 550.0,
    "inclination_deg": 53.0,
    "raan_deg": 0.0,
    "arg_perigee_deg": 0.0,
    "true_anomaly_deg": 0.0,
    "eccentricity": 0.0,
    "orbits": 1.0,
    "step_s": 30.0,
}

# Sample TLE (ISS) offered as a starting point on the orbit page.
SAMPLE_TLE = {
    "line1": "1 25544U 98067A   24001.50000000  .00016717  00000-0  30000-3 0  9993",
    "line2": "2 25544  51.6400 100.0000 0006703  90.0000 270.0000 15.50000000    07",
}


@app.route("/orbit")
def orbit():
    return render_template(
        "orbit.html",
        defaults=ORBIT_DEFAULTS,
        sample_tle=SAMPLE_TLE,
        re_earth=RE_EARTH,
    )


@app.route("/api/orbit", methods=["POST"])
def api_orbit():
    payload = request.get_json(silent=True) or {}
    mode = str(payload.get("mode", "keplerian")).lower()
    step_s = max(5.0, min(_num(payload, "step_s", ORBIT_DEFAULTS["step_s"]), 600.0))
    orbits = max(_num(payload, "orbits", ORBIT_DEFAULTS["orbits"]), 0.01)

    try:
        if mode == "tle":
            line1 = str(payload.get("line1", "")).strip()
            line2 = str(payload.get("line2", "")).strip()
            if not line1 or not line2:
                return jsonify({"error": "Both TLE lines are required."}), 400
            one_orbit = propagate_tle(line1, line2, step_s=step_s)
            period = one_orbit[-1].seconds if one_orbit else 0.0
            samples = propagate_tle(
                line1, line2, duration_s=period * orbits, step_s=step_s
            )
        else:
            altitude_km = _num(payload, "altitude_km", ORBIT_DEFAULTS["altitude_km"])
            period = orbital_period(semi_major_axis_from_altitude(altitude_km))
            samples = propagate_keplerian(
                altitude_km=altitude_km,
                inclination_deg=_num(payload, "inclination_deg", ORBIT_DEFAULTS["inclination_deg"]),
                raan_deg=_num(payload, "raan_deg", ORBIT_DEFAULTS["raan_deg"]),
                arg_perigee_deg=_num(payload, "arg_perigee_deg", ORBIT_DEFAULTS["arg_perigee_deg"]),
                true_anomaly_deg=_num(payload, "true_anomaly_deg", ORBIT_DEFAULTS["true_anomaly_deg"]),
                eccentricity=_num(payload, "eccentricity", ORBIT_DEFAULTS["eccentricity"]),
                duration_s=period * orbits,
                step_s=step_s,
            )
    except (ValueError, IndexError) as exc:
        return jsonify({"error": str(exc)}), 400

    result = samples_to_dict(samples)
    result["period_min"] = period / 60
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
