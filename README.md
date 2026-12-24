# Starfield

Starfield is a single workspace and release family. Depend on the facade:

```toml
starfield = { version = "0.21", features = ["catalogs", "jpl"] }
```

The default enables core calculations and datastore support. Optional groups
are `catalogs`, `jpl`, and `surfaces`; individual features such as `hipparcos`
let small consumers avoid unrelated dependencies. Python reference testing is
separate (`cargo test -p starfield-core --features python-tests`).

See [the workspace migration guide](docs/workspace-migration.md) for feature
names and migration instructions.

The release contains six packages: `starfield`, `starfield-core`,
`starfield-catalogs`, `starfield-jpl`, `starfield-surfaces`, and `starfield-tools`.
The grouped libraries have no datasource features enabled by default.
Old per-source packages end at 0.17.1; use facade features instead.

Astronomical data reduction toolkit with star catalogs, coordinate systems, and star finding algorithms inspired by Skyfield.

## Features

- Celestial coordinate transformations
- Star catalog management (Hipparcos, GAIA)
- Precession, nutation, and earth rotation calculations
- Time and date handling for astronomical applications
- Planetary constants: NAIF text kernel parsing plus an embedded IAU 2015 table of radii and rotational elements
- Body-fixed reference frames from the IAU rotational elements, matching SPICE `IAU_MARS`, `IAU_MOON` and the rest
- Kernel-free Sun, Moon, planet and Pluto positions (`analytic` feature: VSOP87E, Meeus ELP-2000/82 Moon, Meeus Pluto) that drive `observe`/`apparent`, alt/az, the almanac, eclipses and illumination with no SPK file; worst error against DE440 over 1800–2200 is 0.06–3.8″ for the Sun and planets and 13.6″ for the Moon. The same feature places 19 planetary moons (Phobos to Triton, NAIF names such as `"io"`) for 2000–2050 only, within 2.4″ of JPL Horizons for Mimas and 1.4″ or less for the rest
- Synthetic catalog generation for testing
- Python interoperability for comparing results with Skyfield (optional)

## Installation

```bash
cargo add starfield
```

## Example

```rust
use starfield::time::Time;
use starfield::catalogs::hipparcos::HipparcosCatalog;
use starfield::catalogs::StarCatalog;

fn main() {
    // Create a synthetic Hipparcos catalog for testing
    let catalog = HipparcosCatalog::create_synthetic();
    
    // Get current time
    let time = Time::now();
    
    // Find bright stars
    let bright_stars = catalog.brighter_than(3.0);
    
    println!("Found {} bright stars at {}", bright_stars.len(), time);
    
    // Print the brightest star information
    if let Some(brightest) = catalog.stars().min_by(|a, b| a.mag.partial_cmp(&b.mag).unwrap()) {
        println!(
            "Brightest star: HIP {} (magnitude {:.2})",
            brightest.hip, brightest.mag
        );
    }
}
```

## Command Line Tools

Install the catalog utilities with `cargo install starfield-tools`. The binary
names remain `gaia-excerpt` and `hipparcos-gaia-match`.

Examples for working with star catalogs:

```bash
# Basic catalog statistics
cargo stats --catalog hipparcos --operation stats

# Filter a catalog by magnitude and save it
cargo stats --catalog hipparcos --operation filter --magnitude 6.0 --output bright_stars.bin

# Download Gaia catalog data
cargo run --example gaia_downloader -- --download 1
# Data files resolve through the organisation's pull-through cache; see
# docs/datastore.md for STARFIELD_MIRROR / STARFIELD_ALLOW_UPSTREAM.

# Filter Gaia data by magnitude and export to binary format
cargo run --example gaia_filter -- --input /path/to/gaia_file.csv.gz --output filtered_stars.bin --magnitude 18.0
```

## Python Interoperability

Starfield provides optional Python interoperability for comparing results with the Python Skyfield library:

```bash
# Enable Python comparison tests
cargo test -p starfield-core --features python-tests -- --test-threads=1

# Run example comparing Rust calculations with Skyfield
cargo run --example skyfield_comparison --features python-tests
```

Example code using the Python bridge:

```rust
// This requires the python-tests feature to be enabled
use starfield::pybridge::{PyRustBridge, PythonResult};
use std::convert::TryFrom;

fn compare_with_skyfield() -> anyhow::Result<()> {
    // Create a bridge to Python
    let bridge = PyRustBridge::new()?;
    
    // Run Python code and get the result
    let python_code = r#"
    from skyfield.api import load
    ts = load.timescale()
    t = ts.utc(2023, 8, 15, 12, 0, 0)
    rust(t.tt)  # Return TT Julian Date
    "#;
    
    let result_json = bridge.run_py_to_json(python_code)?;
    let result = PythonResult::try_from(result_json.as_str())?;
    
    match result {
        PythonResult::String(s) => {
            println!("Skyfield result: {}", s);
            // Compare with Rust calculation
        },
        _ => println!("Unexpected result type"),
    }
    
    Ok(())
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.