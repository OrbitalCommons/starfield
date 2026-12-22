# Barycentric radial-velocity correction

With the `analytic` feature, `toposlib::rv_correction_mps(&site, &time, ra_deg,
dec_deg)` returns an optical-convention correction in metres per second. The
site is a `GeographicPosition` (for example `WGS84.latlon(latitude, longitude,
elevation_metres)`); the direction is ICRS, in degrees, at observation time.
Construct the `Time` with the appropriate scale: `Timescale::utc` accepts UTC
calendar components and performs the dynamical-time conversion internally.

For optical measured velocity `v` and correction `b`, the corrected velocity
is `v + b + v*b/c`, not simply `v+b` when sub-m/s precision matters. Positive
correction compensates for motion of the observer toward the target. This is
not an LSR correction or a conversion between radio and optical velocity.

The implementation uses the distant-source form of Wright & Eastman (2014),
Eq. 28: `z_b = gamma * (1 + beta · direction) / (1 - potential/c²) - 1`,
returning `c*z_b`. It includes Earth orbital velocity, site rotation, Lorentz
time dilation and Sun/Earth/Moon/Jupiter-system gravitational potentials.
External-body distances in the gravitational term are geocentric, matching
Astropy's convention; the Earth term uses the site's geocentric radius.

`rv_correction_mps_with_ephemeris(&site, &time, ra_deg, dec_deg, &mut ephemeris)`
is available without `analytic`, returns `Result<f64, StarfieldError>`, and
accepts `SpiceKernel` or any `Ephemeris`. The ephemeris must supply Earth, Sun,
Moon and Jupiter barycenter. It preserves ephemeris errors, including missing
bodies/coverage, and rejects invalid directions, times or nonphysical states.
The convenience function returns NaN if the checked calculation fails.

Both APIs treat the target as infinitely distant and stationary in the supplied
direction. Update coordinates for proper motion yourself. Source parallax,
source space velocity, Shapiro delay and finite-distance light-time terms are
not included. Accuracy also depends on ephemeris quality and the `Time`'s UT1
and polar-motion data; a high-precision SPK does not supply Earth orientation.
There is no blanket cm/s accuracy claim outside the tested grid.

Run the example with:

```sh
cargo run -p starfield-core --example rv_correction --features analytic
```

## Offline validation

`crates/core/src/toposlib/rv_astropy.csv` contains 216 Astropy 8.0.1 results:
three sites (Keck, MeerKAT, Effelsberg), six directions, and twelve epochs from
2000 through 2039, including the original roadmap probe's worst epoch. Both
analytic and bundled DE421 paths must agree within 0.06 m/s; measured maxima
are 0.051398 m/s and 0.047477 m/s respectively on this fixture. The fixture also
contains a classical velocity-dot-direction comparison and a +69.184-second
timing control, so missing relativistic terms and time-scale confusion are
measurable rather than hidden by a permissive tolerance.

`devops/generate_rv_fixture.py` reuses the December 18 roadmap oracle's grid and
pins Astropy 8.0.1, astropy-iers-data 0.2026.7.13.0.54.2, the builtin ERFA
ephemeris, `auto_download=False`, `auto_max_age=None`, and degraded IERS
accuracy warnings. Future UTC/EOP predictions therefore reflect that frozen
configuration; they are test references, not forecasts of real Earth rotation.
No Python or network access is needed by the normal Rust tests. To regenerate
and test the full original 7,200-point grid with the pinned Python environment:

```sh
python devops/generate_rv_fixture.py --full --output /tmp/rv-full.csv
cargo test -p starfield-core --features analytic full_astropy_grid -- --ignored --nocapture
```

References: [Astropy velocity conventions](https://docs.astropy.org/en/stable/coordinates/velocities.html),
[Wright & Eastman (2014)](https://arxiv.org/abs/1409.4774).

The full 7,200-point analytic rerun has a maximum discrepancy of **0.051398
m/s**. Its classical projection differs from the relativistic oracle by up to
4.792155 m/s; the +69.184-second timing control changes it by up to 2.563850 m/s.
These are numerical comparisons under the pinned setup, not an observational
accuracy assessment.
