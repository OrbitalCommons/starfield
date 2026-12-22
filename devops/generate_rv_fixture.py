#!/usr/bin/env python3
"""Regenerate the offline RV oracle; use --full for the original 7,200-row grid.

Based on gr-20261218-160016/rv/oracle.py and oracle2.py. Requires the pinned
Astropy/IERS-data versions below; neither downloads data nor loads an SPK file.
"""
import argparse
from pathlib import Path
import warnings

import astropy
import astropy_iers_data
import astropy.units as u
import numpy as np
from astropy.coordinates import EarthLocation, SkyCoord, get_body_barycentric_posvel, solar_system_ephemeris
from astropy.time import Time, TimeDelta
from astropy.utils import iers

assert astropy.__version__ == "8.0.1", astropy.__version__
assert astropy_iers_data.__version__ == "0.2026.7.13.0.54.2", astropy_iers_data.__version__
iers.conf.auto_download = False
iers.conf.auto_max_age = None
iers.conf.iers_degraded_accuracy = "warn"
solar_system_ephemeris.set("builtin")
warnings.simplefilter("ignore", astropy.utils.exceptions.AstropyWarning)

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--full", action="store_true")
parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "crates/core/src/toposlib/rv_astropy.csv")
args = parser.parse_args()
sites = [(19.8283, -155.4783, 4160.0), (-30.7130, 21.4430, 1038.0), (50.5248, 6.8836, 369.0)]
targets = [(4.88375, 35.0436389), (83.8221, -5.3911), (266.4168, -29.0078), (180., 89.), (10.6847, 41.2690), (300., -60.)]
base = Time("2000-01-01T00:00:00", scale="utc")
# Uniform decade coverage plus the original probe's worst epoch (394).
epochs = range(400) if args.full else [*range(0, 400, 40), 394, 399]
rows = []
for i in epochs:
    date = (base + TimeDelta(i * 36.6, format="jd")).datetime
    hour = i * 7 % 24
    for lat, lon, elev in sites:
        for ra, dec in targets:
            rows.append((date.year, date.month, date.day, hour, lat, lon, elev, ra, dec))
a = np.array(rows)
t = Time([f"{y:04d}-{m:02d}-{d:02d}T{h:02d}:00:00" for y, m, d, h, *_ in rows], scale="utc")
loc = EarthLocation.from_geodetic(a[:, 5] * u.deg, a[:, 4] * u.deg, a[:, 6] * u.m)
coord = SkyCoord(a[:, 7] * u.deg, a[:, 8] * u.deg, frame="icrs")
rv = coord.radial_velocity_correction(obstime=t, location=loc).to_value(u.m / u.s)
shifted = coord.radial_velocity_correction(obstime=t + TimeDelta(69.184, format="sec"), location=loc).to_value(u.m / u.s)
_, earth_v = get_body_barycentric_posvel("earth", t)
_, observer_v = loc.get_gcrs_posvel(t)
classical = ((earth_v + observer_v).xyz.to_value(u.m / u.s) * coord.cartesian.xyz.value).sum(axis=0)
with args.output.open("w") as out:
    out.write("# Astropy 8.0.1, astropy-iers-data 0.2026.7.13.0.54.2; builtin ERFA epv00.\n")
    out.write("# IERS: auto_download=False, auto_max_age=None, iers_degraded_accuracy=warn.\n")
    out.write("# UTC calendar; lat/lon/ra/dec degrees, elevation metres, corrections m/s.\n")
    out.write("# Source: https://docs.astropy.org/en/stable/api/astropy.coordinates.SkyCoord.html\n")
    out.write("# Generator: devops/generate_rv_fixture.py; original grid gr-20261218-160016/rv.\n")
    out.write("y,mo,d,h,lat,lon,elev,ra,dec,rv_mps,shifted_69s_mps,classical_mps\n")
    for row, correction, control, projection in zip(rows, rv, shifted, classical):
        out.write(",".join(map(str, (*row, correction, control, projection))) + "\n")
print(f"Wrote {len(rows)} rows to {args.output}")
