//! Apparent places and alt/az of the Sun, Moon and planets with no kernel.
//!
//! Run with `cargo run -p starfield-core --example analytic_sky --features analytic`.

use starfield_core::analyticlib::AnalyticEphemeris;
use starfield_core::time::Timescale;
use starfield_core::toposlib::WGS84;

fn main() {
    let mut eph = AnalyticEphemeris::new();
    let t = Timescale::default().utc((2026, 3, 20, 4, 30, 0.0));
    let site = WGS84.latlon(-30.2446, -70.7494, 2663.0);
    let observer = site.at(&t, &mut eph).expect("analytic Earth");

    println!(
        "{:<20} {:>10} {:>10} {:>9} {:>9}",
        "body", "RA (h)", "Dec (deg)", "alt", "az"
    );
    for name in [
        "sun",
        "moon",
        "mercury",
        "venus",
        "mars",
        "jupiter barycenter",
        "saturn barycenter",
        "uranus barycenter",
        "neptune barycenter",
        "pluto barycenter",
    ] {
        let apparent = observer
            .observe(name, &mut eph, &t)
            .and_then(|a| a.apparent(&mut eph, &t))
            .expect("analytic body");
        let (ra, dec, _) = apparent.radec(Some(&t));
        let (alt, az, _) = site.altaz(&apparent, &t);
        println!("{name:<20} {ra:>10.5} {dec:>10.4} {alt:>9.3} {az:>9.3}");
    }
}
