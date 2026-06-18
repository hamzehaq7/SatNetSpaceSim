"""Core link-budget calculations for SatNet SpaceSim.

This module is the single source of truth for the physics used across the
project (the paper figures, the simulator, and the web app). All formulas
live here so they are never duplicated.
"""

from math import pi, log10, cos, sin, sqrt

import numpy as np
from scipy.special import erfc

# Physical constants
K_BOLTZMANN = 1.381e-23  # Boltzmann constant (J/K)
C_LIGHT = 3e8            # speed of light (m/s)
RE_EARTH = 6371000       # radius of earth (m)


def degrees_to_radians(degrees):
    """Convert degrees to radians."""
    return degrees * pi / 180


def db_to_linear(value_db):
    """Convert a value in decibels to its linear ratio."""
    return 10 ** (value_db / 10)


def linear_to_db(value):
    """Convert a linear ratio to decibels."""
    return 10 * log10(value)


def dbm_to_watts(power_dbm):
    """Convert power in dBm to watts."""
    return db_to_linear(power_dbm) / 1000


def wavelength(frequency_hz):
    """Wavelength (m) for a given frequency (Hz)."""
    return C_LIGHT / frequency_hz


def slant_range(height_m, elevation_deg):
    """Slant-range distance (m) from a ground station to the satellite.

    height_m: satellite altitude above Earth's surface (m)
    elevation_deg: elevation angle (degrees)
    """
    e = degrees_to_radians(elevation_deg)
    term1 = (height_m + RE_EARTH) ** 2 / RE_EARTH ** 2
    term2 = cos(e) ** 2
    term3 = sqrt(term1 - term2)
    return RE_EARTH * (term3 - sin(e))


def free_space_loss(distance_m, lemda):
    """Free-space path loss (linear ratio)."""
    return (4 * pi * distance_m / lemda) ** 2


def snr(pt_w, gt, gr, total_loss, temperature_k, data_rate_bps):
    """Signal-to-noise ratio (linear ratio)."""
    return pt_w * gt * gr / (K_BOLTZMANN * temperature_k * total_loss * data_rate_bps)


def ber_psk(gamma, m_order):
    """Bit error rate for M-PSK given linear SNR ``gamma``."""
    return erfc(np.sqrt(4 * gamma) * sin(pi / m_order)) / 4


def ber_qam(gamma, m_order):
    """Bit error rate for M-QAM given linear SNR ``gamma``."""
    return (2 / 4) * (1 - (1 / np.sqrt(m_order))) * erfc(
        np.sqrt(3 * 4 * gamma / (2 * (m_order - 1)))
    )


def link_budget(
    height_m,
    elevation_deg,
    frequency_hz,
    pt_dbm,
    gt_db,
    gr_db,
    temperature_k,
    data_rate_bps,
    l_other_db=0.0,
    modulation="psk",
    m_order=16,
):
    """Compute a full link budget for a single geometry.

    Returns a dict of both linear and dB quantities plus the BER for the
    requested modulation. This is the routine the web app and simulator call.
    """
    lemda = wavelength(frequency_hz)
    gt = db_to_linear(gt_db)
    gr = db_to_linear(gr_db)
    pt_w = dbm_to_watts(pt_dbm)
    l_other = db_to_linear(l_other_db)

    distance = slant_range(height_m, elevation_deg)
    fsl = free_space_loss(distance, lemda)
    total_loss = fsl * l_other
    gamma = snr(pt_w, gt, gr, total_loss, temperature_k, data_rate_bps)

    result = {
        "wavelength_m": lemda,
        "distance_m": distance,
        "distance_km": distance / 1000,
        "free_space_loss_db": linear_to_db(fsl),
        "total_loss_db": linear_to_db(total_loss),
        "snr": gamma,
        "snr_db": linear_to_db(gamma),
        "modulation": modulation,
        "m_order": m_order,
    }

    mod = (modulation or "").lower()
    if mod == "psk":
        result["ber"] = float(ber_psk(gamma, m_order))
    elif mod == "qam":
        result["ber"] = float(ber_qam(gamma, m_order))
    else:
        result["ber"] = None

    return result


def sweep_elevation(
    height_m,
    elevation_deg_list,
    frequency_hz,
    pt_dbm,
    gt_db,
    gr_db,
    temperature_k,
    data_rate_bps,
    l_other_db=0.0,
):
    """Compute link-budget quantities across a list of elevation angles.

    Returns parallel lists: free-space loss (dB), total loss (dB),
    SNR (dB), and distance (m) -- matching the legacy ``Ep`` interface used
    by the paper figures.
    """
    lemda = wavelength(frequency_hz)
    gt = db_to_linear(gt_db)
    gr = db_to_linear(gr_db)
    pt_w = dbm_to_watts(pt_dbm)
    l_other = db_to_linear(l_other_db)

    fsl_db, total_db, snr_db, distances = [], [], [], []
    for elevation in elevation_deg_list:
        distance = slant_range(height_m, elevation)
        fsl = free_space_loss(distance, lemda)
        total_loss = fsl * l_other
        gamma = snr(pt_w, gt, gr, total_loss, temperature_k, data_rate_bps)

        distances.append(distance)
        fsl_db.append(linear_to_db(fsl))
        total_db.append(linear_to_db(total_loss))
        snr_db.append(linear_to_db(gamma))

    return fsl_db, total_db, snr_db, distances
