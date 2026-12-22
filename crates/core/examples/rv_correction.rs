//! Run: cargo run -p starfield-core --example rv_correction --features analytic
use starfield_core::constants::C;
use starfield_core::toposlib::{rv_correction_mps, WGS84};
use starfield_core::Timescale;

fn main() {
    let site = WGS84.latlon(19.8283, -155.4783, 4160.0);
    let time = Timescale::default().utc((2016, 6, 4, 0, 0, 0.0));
    let correction = rv_correction_mps(&site, &time, 4.88375, 35.0436389);
    let measured_rv = 10_000.0; // optical convention, m/s
    let barycentric_rv = measured_rv + correction + measured_rv * correction / C;
    println!("Correction: {correction:.3} m/s; corrected RV: {barycentric_rv:.3} m/s");
}
