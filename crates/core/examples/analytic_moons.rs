//! Where the planetary moons stand around their planets, with no kernel.
//!
//! Prints each moon's geocentric astrometric offset from its planet (east and
//! north, in arcsec; the system barycentre for Jupiter to Neptune) and how
//! far behind the planet it is along the line of sight, then shows that a
//! date outside 2000–2050 is refused.
//!
//! Run with `cargo run -p starfield-core --example analytic_moons --features analytic`.

use starfield_core::analyticlib::{AnalyticBody, AnalyticEphemeris, Satellite};
use starfield_core::constants::AU_KM;
use starfield_core::positions::Ephemeris;
use starfield_core::time::Timescale;

fn main() {
    let mut eph = AnalyticEphemeris::new();
    let ts = Timescale::default();
    let t = ts.utc((2026, 12, 22, 0, 0, 0.0));
    let earth = eph.body_at("earth", &t).expect("analytic Earth");

    println!(
        "{:<10} {:>12} {:>12} {:>14}",
        "moon", "east (\")", "north (\")", "behind (km)"
    );
    for satellite in Satellite::ALL {
        let primary = match satellite.primary() {
            AnalyticBody::Mars => "mars",
            AnalyticBody::Jupiter => "jupiter barycenter",
            AnalyticBody::Saturn => "saturn barycenter",
            AnalyticBody::Uranus => "uranus barycenter",
            _ => "neptune barycenter",
        };
        let name = satellite.name();
        let moon = earth
            .observe(name, &mut eph, &t)
            .expect("moon in 2000-2050");
        let planet = earth.observe(primary, &mut eph, &t).expect("planet");

        let (ra_m, dec_m, dist_m) = moon.radec(None);
        let (ra_p, dec_p, dist_p) = planet.radec(None);
        let d_ra_hours = (ra_m - ra_p + 12.0).rem_euclid(24.0) - 12.0;
        let east = d_ra_hours * 15.0 * 3600.0 * dec_p.to_radians().cos();
        let north = (dec_m - dec_p) * 3600.0;
        let behind_km = (dist_m - dist_p) * AU_KM;
        println!("{name:<10} {east:>12.2} {north:>12.2} {behind_km:>14.0}");
    }

    let t = ts.utc((1990, 1, 1, 0, 0, 0.0));
    let earth = eph.body_at("earth", &t).expect("analytic Earth");
    match earth.observe("io", &mut eph, &t) {
        Ok(_) => println!("\nio in 1990: unexpectedly placed"),
        Err(e) => println!("\nio in 1990: {e}"),
    }
}
