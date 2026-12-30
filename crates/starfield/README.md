# Starfield

[![crates.io](https://img.shields.io/crates/v/starfield.svg)](https://crates.io/crates/starfield)
[![docs.rs](https://docs.rs/starfield/badge.svg)](https://docs.rs/starfield)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/OrbitalCommons/starfield/blob/main/LICENSE)

Pure-Rust positional astronomy in the spirit of Python's
[Skyfield](https://rhodesmill.org/skyfield/). It has no C dependencies and builds
for WebAssembly. It covers:

- **Time scales**: UTC, TAI, TT, TDB, UT1 with leap seconds and ΔT.
- **Ephemerides**: JPL SPICE SPK/PCK kernels (DE440 and others), or kernel-free
  analytic Sun, Moon, planets and Pluto (VSOP87, ELP-2000/82), plus 19 planetary
  moons for 2000–2050, with the `analytic` feature.
- **Coordinates**: ICRS, ecliptic, galactic, ITRS, topocentric alt/az, IAU
  body-fixed frames, precession, nutation, aberration and light-time.
- **Satellites**: SGP4 propagation from TLEs or OMM JSON, rise/culminate/set events and sub-points.
- **Almanac**: rise/set, twilight, Moon phases, seasons, eclipses and illumination.
- **Star catalogs** (optional): Gaia DR1–DR4, Hipparcos, MAST, NASA-Sloan Atlas,
  bright galaxies.
- **Solar System clients** (optional): JPL Horizons, the Small-Body Database,
  the Minor Planet Center and Rubin Observatory.
- **Planetary surfaces** (optional): maps, reflectance library, planet and solar spectra.
- **Image tools**: DAOFind/IRAF-style star finding.

Results are checked against Skyfield in the test suite.

## Install

```toml
starfield = { version = "0.23", features = ["catalogs", "jpl"] }
```

## Example

Where the Sun, Moon and planets are in the sky from Cerro Pachón, with no
ephemeris file (needs the `analytic` feature):

```rust,ignore
use starfield::analyticlib::AnalyticEphemeris;
use starfield::time::Timescale;
use starfield::toposlib::WGS84;

let mut eph = AnalyticEphemeris::new();
let t = Timescale::default().utc((2026, 3, 20, 4, 30, 0.0));
let site = WGS84.latlon(-30.2446, -70.7494, 2663.0);
let observer = site.at(&t, &mut eph)?;

for name in ["sun", "moon", "mars", "jupiter barycenter"] {
    let apparent = observer.observe(name, &mut eph, &t)?.apparent(&mut eph, &t)?;
    let (alt, az, _) = site.altaz(&apparent, &t);
    println!("{name}: alt {alt:.2}°, az {az:.2}°");
}
```

More examples, including satellite tracking, Horizons lookups and Gaia queries,
are in [`crates/starfield/examples`](https://github.com/OrbitalCommons/starfield/tree/main/crates/starfield/examples).

## Features

| Feature | Enables |
|---|---|
| `datastore` (default) | Cached downloads of kernels and catalog files |
| `download` | Direct kernel and catalog downloads without the cache (implied by `datastore`) |
| `image` (default) | Star finding in images (`starfield::image`) |
| `random` (default) | Synthetic catalogs and orbits, `RandomEquatorial`, Monte Carlo significance tests |
| `units` (default) | Type-safe quantities built on `uom` (`starfield::units`) |
| `analytic` | Kernel-free Sun, Moon, planet and Pluto positions, and 19 planetary moons for 2000–2050 |
| `catalogs` | `gaia`, `gaia-extended`, `bright-galaxies`, `hipparcos`, `mast`, `nsa` |
| `gaia-dr4` / `gaia-all` | Gaia DR4 Parquet reader / every Gaia release |
| `jpl` | `horizons`, `sbdb`, `mpc`, `rubin` |
| `surfaces` | `planet-maps`, `reflectance-library`, `planet-spectra`, `solar-spectrum` |
| `all-data` | Every data source above |

Each source can also be enabled on its own, for example `hipparcos` or `horizons`,
so small consumers avoid unrelated dependencies. Core APIs keep their paths
(`starfield::planetlib`, `starfield::time`, etc.).

See the [migration guide](https://github.com/OrbitalCommons/starfield/blob/main/docs/workspace-migration.md).
Version 0.18 consolidated the datasource packages into `starfield-catalogs`,
`starfield-jpl` and `starfield-surfaces`, preserving the facade paths above.
Old per-source package users should migrate to facade features.

## Browser WebAssembly

For `wasm32-unknown-unknown`, use the portable core without native data services:

```toml
starfield = { version = "0.23", default-features = false }
```

Coordinate and time calculations and in-memory parsers are available. For example,
`starfield::jplephem::spk::SPK::from_bytes` accepts an ephemeris downloaded by the
host. The `random` feature selects the JavaScript entropy backend on this target.
The `datastore` default and network datasource features remain native-only;
filesystem caches and memory-mapped file APIs are not browser storage APIs.
Blocking download implementations return an unsupported-operation error on WASM.
Fetch data asynchronously in the host and pass the bytes into Rust instead.

## Links

- Project page: <https://orbitalcommons.github.io/projects/starfield/>
- API docs: <https://docs.rs/starfield>
- Source and issues: <https://github.com/OrbitalCommons/starfield>
