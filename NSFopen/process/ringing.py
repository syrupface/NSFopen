# -*- coding: utf-8 -*-
"""
Ringing Mode analysis of force curves (Dokukin and Sokolov, Sci. Rep. 7, 11828 (2017)).

After the tip leaves the sample the cantilever rings freely. Sub-resonance modes recorded without the low-pass filter
(e.g. WaveMode NMA) keep this ringing, and it tells where and with which force the tip really let go:

  D  the adhesion point: the minimum of the retract (the usual adhesion, "pull-off")
  E  the disconnection point: where the measured force meets the lower envelope of the free ringing, extrapolated
     back in time. The force there is the restored adhesion: the force the last contact held before it broke
  B* the zero-force point of the retract: where the force crosses zero before the pull-off (the surface)

Values (positions are tip positions, delta = x - F/k, so they do not depend on the cantilever bending):

  restored adhesion            -F(E), the ringing envelope at the disconnection
  pull-off neck height         delta(B*) - delta(D): how far the tip pulled the sample before the pull-off
  disconnection distance       delta(B*) - delta(E): the neck and the molecules stretched until the tip let go
  disconnection energy loss    (F(D)^2 - F(E)^2) / 2k: the energy lost between D and E
  zero-force / adhesion / disconnection height   -x at B*, D and E (piezo heights, as "height (contact)")
  ringing frequency, Q, amplitude, fit R^2       of the free ringing (a damped cosine)
  release time                 t(E) - t(D): how long the neck held on after the pull-off
  release                      0 snap (E within one ringing cycle of D: brittle, the tip jumps off and rings),
                               1 gradual (a neck that thins and lets go later, with less force),
                               2 still attached (the force is still below zero at the end of the data)
  residual force               the pull still on the tip at the end of the retract (mean of its last tenth)

A sticky, viscous contact (soft polymers) may not let go within the retract of a fast ramp: the force only creeps
back towards zero. For periodic curves the search for the ringing goes on into the next period (tail_t, tail_force);
if the force never comes back to zero the curve is "still attached" (StillAttached, with the values that do not need
the ringing: residual force, the heights and neck height before the pull-off).

The ringing is fitted as c + A exp(-(t - t1)/tau) cos(2 pi f (t - t1) + phi) from the first upward zero crossing
after the pull-off to the end of the retract (and, for periodic curves such as WaveMode NMA, the free start of the
next period). Frequency and Q are fitted per curve unless given (from a thermal tune near the surface).
"""

import math
from typing import Optional

import numpy as np
from scipy.optimize import least_squares


class RingingError(Exception):
    pass


class StillAttached(RingingError):
    """ The force never comes back to zero: no free ringing. values: those that do not need it. """

    def __init__(self, message: str, values: dict):
        super().__init__(message)
        self.values = values


VALUES = [("restored adhesion", "N"), ("pull-off neck height", "m"), ("disconnection distance", "m"),
          ("disconnection energy loss", "J"), ("zero-force height", "m"), ("adhesion height", "m"),
          ("disconnection height", "m"), ("ringing frequency", "Hz"), ("ringing Q", ""), ("ringing amplitude", "N"),
          ("ringing fit R²", ""), ("release time", "s"), ("release", ""), ("residual force", "N")]
RELEASES = {0: "snap", 1: "gradual", 2: "still attached"}
RESIDUAL_SHARE = 0.1                   # the end of the retract that gives the residual force

MIN_POINTS = 8                         # points of the ringing to fit
MAX_Q = 2000.0                         # fitted Q above it: the ringing does not decay within the data
MIN_PER_CYCLE = 2.5                    # samples per ringing cycle: below, the ringing is not resolved


def _interpolate(t, a, i, frac):
    return float(a[i - 1] + frac * (a[i] - a[i - 1]))


def _linear_part(tt, f, tau, y):
    """ Least squares of y = c + a e cos(w t) + b e sin(w t) for given f, tau: (coefficients, model). """
    e = np.exp(-tt / tau)
    w = 2 * np.pi * f * tt
    m = np.column_stack([np.ones_like(tt), e * np.cos(w), e * np.sin(w)])
    coef, *_ = np.linalg.lstsq(m, y, rcond=None)
    return coef, m @ coef


def fit_ringing(t: np.ndarray, y: np.ndarray, f0: float = 0.0, q: float = 0.0) -> dict:
    """ Damped cosine through (t, y) (t from 0): c, amplitude, frequency, tau, Q, phase, R^2.
        f0, q > 0: fixed, else fitted (the frequency starts from the peak of the spectrum). """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    if t.size < MIN_POINTS:
        raise RingingError("Too few points after the pull-off to fit the ringing.")
    dt = float(np.median(np.diff(t)))
    if not dt > 0:
        raise RingingError("The time of the curve does not increase.")
    span = float(t[-1] - t[0])
    nyquist = 0.5 / dt
    if f0 > 0:
        if f0 * dt * MIN_PER_CYCLE > 1:
            raise RingingError(f"The ringing ({f0:.4g} Hz) is too fast for the sampling ({1 / dt:.4g} Hz).")
        f_start = f0
    else:
        # the spectrum of the evenly resampled ringing, zero padded: its peak above the lowest frequencies
        grid = np.arange(t[0], t[-1] + 0.5 * dt, dt)
        values = np.interp(grid, t, y) - np.mean(y)
        size = 1 << int(math.ceil(math.log2(max(16 * grid.size, 256))))
        power = np.abs(np.fft.rfft(values * np.hanning(grid.size), size)) ** 2
        freqs = np.fft.rfftfreq(size, dt)
        usable = (freqs > 1.5 / span) & (freqs < 2 * nyquist / MIN_PER_CYCLE)
        if not usable.any():
            raise RingingError("The ringing is too short to find its frequency.")
        f_start = float(freqs[usable][np.argmax(power[usable])])
    tau_start = (q if q > 0 else 30.0) / (math.pi * f_start)

    scale = float(np.std(y)) or 1.0           # residuals of order 1 (forces of nN would stop the solver at once)

    def residual(p):
        f = f0 if f0 > 0 else p[0]
        tau = q / (math.pi * f) if q > 0 else math.exp(p[-1])
        return (_linear_part(t, f, tau, y)[1] - y) / scale

    p0, lower, upper = [], [], []
    if not f0 > 0:
        p0.append(f_start)
        lower.append(f_start * 0.8)
        upper.append(min(f_start * 1.2, nyquist))
    if not q > 0:
        p0.append(math.log(tau_start))
        lower.append(math.log(0.3 * dt))
        upper.append(math.log(MAX_Q / (math.pi * (f0 if f0 > 0 else 1.2 * f_start))))
    if p0:
        best = None
        starts = [p0] if q > 0 else [p0[:-1] + [math.log(v / (math.pi * f_start))] for v in (3.0, 30.0, 300.0)]
        for start in starts:
            start = np.clip(start, np.array(lower) + 1e-12, np.array(upper) - 1e-12)
            r = least_squares(residual, start, bounds=(lower, upper), x_scale="jac")
            if best is None or r.cost < best.cost:
                best = r
        p = best.x
    else:
        p = []
    f = f0 if f0 > 0 else float(p[0])
    tau = q / (math.pi * f) if q > 0 else math.exp(float(p[-1]))
    (c, a, b), model = _linear_part(t, f, tau, y)
    total = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y - model) ** 2)) / total if total > 0 else math.nan
    return {"offset": float(c), "amplitude": float(math.hypot(a, b)), "frequency": f, "tau": tau,
            "Q": math.pi * f * tau, "phase": float(math.atan2(-b, a)), "R2": r2}


def analyze(t: np.ndarray, x: np.ndarray, force: np.ndarray, delta: np.ndarray, k: float,
            tail_t: Optional[np.ndarray] = None, tail_force: Optional[np.ndarray] = None,
            f0: float = 0.0, q: float = 0.0, detail: Optional[dict] = None, pull_off: Optional[int] = None,
            tail_x: Optional[np.ndarray] = None) -> dict:
    """ Ringing Mode values of a retract in time order (t in s, x piezo towards the sample in m, force in N with the
        baseline removed, delta = x - F/k). tail_t, tail_force: free ringing after the retract (e.g. the start of
        the next period of a periodic ramp, its time continuing the retract's). Returns {name: (value, unit)};
        detail (a dict) gets the times of D, E and B*, the ringing fit (start t1, offset, amplitude, frequency, tau,
        phase) and the fitted span, to draw them. pull_off: index of the adhesion minimum D (default: the minimum
        of the retract; spectroscopy.first_dip keeps the ringing out of it). tail_x: the piezo (or free wave)
        position of the tail, for the disconnection height and distance if the tip lets go there. Raises
        StillAttached if the force does not come back to zero. """
    t, x, force, delta = (np.asarray(a, float) for a in (t, x, force, delta))
    if t.size != force.size:
        raise RingingError("The curve has no time for every point.")
    d = int(np.argmin(force)) if pull_off is None else int(pull_off)
    f_adhesion = -float(force[d])
    if not f_adhesion > 0:
        raise RingingError("No adhesion (the retract never pulls on the tip).")
    n_retract = t.size
    tail = max(int(math.ceil(RESIDUAL_SHARE * (n_retract - d))), 1)
    values = {"adhesion height": (-float(x[d]), "m"), "residual force": (-float(np.mean(force[-tail:])), "N")}
    # the surface: the zero crossing of the force before the pull-off
    before = np.nonzero((force[:d] >= 0) & (force[1:d + 1] < 0))[0]
    if before.size:
        b = int(before[-1]) + 1
        frac_b = float(force[b - 1] / (force[b - 1] - force[b]))
        x_b, delta_b = _interpolate(t, x, b, frac_b), _interpolate(t, delta, b, frac_b)
        values["zero-force height"] = (-x_b, "m")
        values["pull-off neck height"] = (float(delta_b - delta[d]), "m")
        if detail is not None:
            detail["t_zero"] = _interpolate(t, t, b, frac_b)
    # the retract followed by the tail (the start of the next period of a periodic ramp)
    if tail_t is not None and tail_force is not None and len(tail_t):
        tf = np.asarray(tail_force, float)
        tx = np.asarray(tail_x, float) if tail_x is not None else np.full(tf.size, math.nan)
        t = np.concatenate([t, np.asarray(tail_t, float)])
        force = np.concatenate([force, tf])
        x = np.concatenate([x, tx])
        delta = np.concatenate([delta, tx - tf / k])
    # the ringing: from the first upward zero crossing after the pull-off
    after = np.nonzero((force[d + 1:-1] < 0) & (force[d + 2:] >= 0))[0]
    if not after.size:
        held = float(t[-1] - t[d])
        values.update({"release": (2, ""), "release time": (math.nan, "s")})
        raise StillAttached(f"Still attached: the tip still pulls with {values['residual force'][0] * 1e9:.2g} nN at "
                            f"the end, {held * 1e6:.3g} µs after the pull-off. No free ringing to fit.", values)
    start = d + 2 + int(after[0])
    rt, ry = t[start:], force[start:]
    t1 = float(t[start])
    ring = fit_ringing(rt - t1, ry, f0, q)

    def envelope(time):                   # the lower envelope of the ringing
        return ring["offset"] - ring["amplitude"] * np.exp(-(time - t1) / ring["tau"])

    # the disconnection: where the force (rising from the pull-off) meets the envelope
    gap = force[d:start + 1] - envelope(t[d:start + 1])
    if gap[0] >= 0:
        e, frac = d + 1, 0.0                  # already on the envelope at the pull-off: a sharp disconnection
        t_e, x_e, delta_e = t[d], x[d], delta[d]
    else:
        above = np.nonzero(gap >= 0)[0]
        if not above.size:
            raise RingingError("The force does not meet the ringing envelope.")
        e = d + int(above[0])
        frac = float(-gap[above[0] - 1] / (gap[above[0]] - gap[above[0] - 1]))
        t_e, x_e = _interpolate(t, t, e, frac), _interpolate(t, x, e, frac)
    f_restored = max(-float(envelope(t_e)), 0.0)
    if gap[0] >= 0:
        f_restored = min(f_restored, f_adhesion)
    else:
        delta_e = x_e + f_restored / k        # the tip position under the restored adhesion force
    release_time = float(t_e - t[d])
    values.update({"restored adhesion": (f_restored, "N"),
                   "disconnection energy loss": ((f_adhesion ** 2 - f_restored ** 2) / (2 * k), "J"),
                   "disconnection height": (-float(x_e), "m"),
                   "ringing frequency": (ring["frequency"], "Hz"), "ringing Q": (ring["Q"], ""),
                   "ringing amplitude": (ring["amplitude"], "N"), "ringing fit R²": (ring["R2"], ""),
                   "release time": (release_time, "s"),
                   "release": (0 if release_time * ring["frequency"] < 1.0 else 1, "")})
    if "zero-force height" in values:
        values["disconnection distance"] = (float(delta_b - delta_e), "m")
    if detail is not None:
        detail.update({"t_adhesion": float(t[d]), "t_disconnection": float(t_e), "t1": t1,
                       "release": values["release"][0], "release_time": release_time,
                       "t_end": float(rt[-1]), "restored": f_restored, "adhesion": f_adhesion,
                       **{key: ring[key] for key in ("offset", "amplitude", "frequency", "tau", "phase")}})
    return values


def ringing_model(detail: dict, t: np.ndarray) -> tuple:
    """ The fitted ringing and its lower envelope at times t (from a detail dict of analyze). """
    s = np.asarray(t, float) - detail["t1"]
    decay = np.exp(-s / detail["tau"])
    wave = detail["offset"] + detail["amplitude"] * decay * np.cos(2 * np.pi * detail["frequency"] * s +
                                                                    detail["phase"])
    return wave, detail["offset"] - detail["amplitude"] * decay
