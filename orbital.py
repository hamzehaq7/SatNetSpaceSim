"""Orbital propagation for SatNet SpaceSim.

Propagates a satellite over time and returns its position in several frames
(ECI, ECEF, geodetic lat/lon/alt). Two propagators are provided:

- ``propagate_keplerian`` — analytic two-body propagation from classical
  orbital elements (good for idealized circular/elliptical LEO studies).
- ``propagate_tle`` — SGP4 propagation from a real Two-Line Element set
  (lets you drop in Starlink / OneWeb / any catalogued object).

All angles are in degrees at the public API boundary; internally we work in
radians. Distances are in metres and times in seconds unless noted.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import (
    atan2,
    cos,
    degrees,
    pi,
    radians,
    sin,
    sqrt,
)

from sgp4.api import Satrec, jday

# Physical constants
MU_EARTH = 3.986004418e14   # Earth's gravitational parameter (m^3/s^2)
RE_EARTH = 6378137.0        # Earth equatorial radius, WGS84 (m)
OMEGA_EARTH = 7.2921159e-5  # Earth's rotation rate (rad/s)


@dataclass
class StateVector:
    """A single propagated sample."""

    time: datetime          # UTC timestamp
    seconds: float          # seconds since the start of propagation
    eci: tuple              # (x, y, z) in the inertial frame (m)
    ecef: tuple             # (x, y, z) in the Earth-fixed frame (m)
    latitude_deg: float     # geodetic latitude (deg)
    longitude_deg: float    # longitude (deg, -180..180)
    altitude_km: float      # height above the ellipsoid (km)


def semi_major_axis_from_altitude(altitude_km):
    """Semi-major axis (m) for a circular orbit at the given altitude (km)."""
    return RE_EARTH + altitude_km * 1000


def orbital_period(semi_major_axis_m):
    """Keplerian orbital period (s) for a given semi-major axis (m)."""
    return 2 * pi * sqrt(semi_major_axis_m ** 3 / MU_EARTH)


def solve_kepler(mean_anomaly, eccentricity, tol=1e-10, max_iter=100):
    """Solve Kepler's equation M = E - e*sin(E) for the eccentric anomaly E."""
    e = eccentricity
    M = (mean_anomaly + pi) % (2 * pi) - pi  # normalize to [-pi, pi]
    E = M if e < 0.8 else pi
    for _ in range(max_iter):
        delta = (E - e * sin(E) - M) / (1 - e * cos(E))
        E -= delta
        if abs(delta) < tol:
            break
    return E


def julian_date(dt):
    """Julian Date for a timezone-aware UTC datetime."""
    dt = dt.astimezone(timezone.utc)
    y, m = dt.year, dt.month
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    day_fraction = (
        dt.hour + dt.minute / 60 + (dt.second + dt.microsecond / 1e6) / 3600
    ) / 24
    return (
        int(365.25 * (y + 4716))
        + int(30.6001 * (m + 1))
        + dt.day
        + b
        - 1524.5
        + day_fraction
    )


def gmst(dt):
    """Greenwich Mean Sidereal Time (radians) for a UTC datetime."""
    jd = julian_date(dt)
    t = (jd - 2451545.0) / 36525.0
    gmst_deg = (
        280.46061837
        + 360.98564736629 * (jd - 2451545.0)
        + 0.000387933 * t * t
        - t * t * t / 38710000.0
    )
    return radians(gmst_deg % 360.0)


def eci_to_ecef(r_eci, theta):
    """Rotate an ECI vector into the ECEF frame by sidereal angle ``theta``."""
    x, y, z = r_eci
    cos_t, sin_t = cos(theta), sin(theta)
    return (
        cos_t * x + sin_t * y,
        -sin_t * x + cos_t * y,
        z,
    )


def ecef_to_geodetic(r_ecef):
    """Convert an ECEF vector (m) to WGS84 geodetic lat/lon (deg) and alt (km)."""
    x, y, z = r_ecef
    a = RE_EARTH
    f = 1 / 298.257223563
    b = a * (1 - f)
    e2 = f * (2 - f)
    ep2 = (a * a - b * b) / (b * b)

    p = sqrt(x * x + y * y)
    longitude = atan2(y, x)
    theta = atan2(z * a, p * b)
    latitude = atan2(
        z + ep2 * b * sin(theta) ** 3,
        p - e2 * a * cos(theta) ** 3,
    )
    n = a / sqrt(1 - e2 * sin(latitude) ** 2)
    altitude = p / cos(latitude) - n
    return degrees(latitude), degrees(longitude), altitude / 1000


def _kepler_state(elements, t):
    """ECI position (m) at time ``t`` (s after epoch) for classical elements."""
    a = elements["a"]
    e = elements["e"]
    inc = elements["i"]
    raan = elements["raan"]
    argp = elements["argp"]
    n = sqrt(MU_EARTH / a ** 3)  # mean motion (rad/s)

    M = elements["M0"] + n * t
    E = solve_kepler(M, e)
    nu = 2 * atan2(
        sqrt(1 + e) * sin(E / 2),
        sqrt(1 - e) * cos(E / 2),
    )
    r = a * (1 - e * cos(E))

    # Position in the perifocal frame
    x_p = r * cos(nu)
    y_p = r * sin(nu)

    cos_O, sin_O = cos(raan), sin(raan)
    cos_i, sin_i = cos(inc), sin(inc)
    cos_w, sin_w = cos(argp), sin(argp)

    # Perifocal -> ECI rotation
    x = (cos_O * cos_w - sin_O * sin_w * cos_i) * x_p + (
        -cos_O * sin_w - sin_O * cos_w * cos_i
    ) * y_p
    y = (sin_O * cos_w + cos_O * sin_w * cos_i) * x_p + (
        -sin_O * sin_w + cos_O * cos_w * cos_i
    ) * y_p
    z = (sin_w * sin_i) * x_p + (cos_w * sin_i) * y_p
    return (x, y, z)


def propagate_keplerian(
    altitude_km,
    inclination_deg,
    raan_deg=0.0,
    arg_perigee_deg=0.0,
    true_anomaly_deg=0.0,
    eccentricity=0.0,
    duration_s=None,
    step_s=30.0,
    epoch=None,
):
    """Propagate a two-body orbit from classical elements.

    Returns a list of ``StateVector`` samples. ``duration_s`` defaults to one
    full orbital period. For a circular orbit (eccentricity 0) the true anomaly
    is simply the position along the orbit.
    """
    epoch = epoch or datetime.now(timezone.utc)
    a = semi_major_axis_from_altitude(altitude_km)
    period = orbital_period(a)
    if duration_s is None:
        duration_s = period

    # Initial mean anomaly from the given true anomaly.
    nu0 = radians(true_anomaly_deg)
    E0 = 2 * atan2(
        sqrt(1 - eccentricity) * sin(nu0 / 2),
        sqrt(1 + eccentricity) * cos(nu0 / 2),
    )
    M0 = E0 - eccentricity * sin(E0)

    elements = {
        "a": a,
        "e": eccentricity,
        "i": radians(inclination_deg),
        "raan": radians(raan_deg),
        "argp": radians(arg_perigee_deg),
        "M0": M0,
    }

    samples = []
    t = 0.0
    while t <= duration_s + 1e-9:
        when = epoch + timedelta(seconds=t)
        r_eci = _kepler_state(elements, t)
        r_ecef = eci_to_ecef(r_eci, gmst(when))
        lat, lon, alt = ecef_to_geodetic(r_ecef)
        samples.append(
            StateVector(when, t, r_eci, r_ecef, lat, lon, alt)
        )
        t += step_s
    return samples


def propagate_tle(line1, line2, duration_s=None, step_s=30.0, epoch=None):
    """Propagate a TLE with SGP4.

    Returns a list of ``StateVector`` samples. ``epoch`` defaults to the TLE's
    own epoch; ``duration_s`` defaults to one orbital period derived from the
    TLE mean motion.
    """
    sat = Satrec.twoline2rv(line1, line2)

    if epoch is None:
        epoch = datetime(2000, 1, 1, 12, tzinfo=timezone.utc) + timedelta(
            days=sat.jdsatepoch + sat.jdsatepochF - 2451545.0
        )
    if duration_s is None:
        # sat.no_kozai is radians/min; period in seconds.
        duration_s = 2 * pi / sat.no_kozai * 60

    samples = []
    t = 0.0
    while t <= duration_s + 1e-9:
        when = epoch + timedelta(seconds=t)
        jd, fr = jday(
            when.year, when.month, when.day,
            when.hour, when.minute, when.second + when.microsecond / 1e6,
        )
        error, r_km, _ = sat.sgp4(jd, fr)
        if error != 0:
            raise ValueError(f"SGP4 propagation error code {error}")
        r_eci = tuple(component * 1000 for component in r_km)  # km -> m
        r_ecef = eci_to_ecef(r_eci, gmst(when))
        lat, lon, alt = ecef_to_geodetic(r_ecef)
        samples.append(
            StateVector(when, t, r_eci, r_ecef, lat, lon, alt)
        )
        t += step_s
    return samples


def samples_to_dict(samples):
    """Serialize a list of ``StateVector`` samples for JSON transport."""
    return {
        "seconds": [s.seconds for s in samples],
        "time": [s.time.isoformat() for s in samples],
        "eci": [list(s.eci) for s in samples],
        "ecef": [list(s.ecef) for s in samples],
        "latitude_deg": [s.latitude_deg for s in samples],
        "longitude_deg": [s.longitude_deg for s in samples],
        "altitude_km": [s.altitude_km for s in samples],
    }
