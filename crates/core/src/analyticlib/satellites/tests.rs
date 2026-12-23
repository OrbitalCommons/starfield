use super::*;
use crate::analyticlib::AnalyticEphemeris;
use crate::constants::{AU_KM, DAY_S};
use crate::positions::Ephemeris;
use crate::time::Timescale;

/// JPL Horizons truth, fetched 2026-12-22:
///
/// * `planetocentric`: geometric moon-minus-planet vectors (ICRF, km) on a
///   293-day TDB grid, 62 epochs per moon inside 2000–2050;
/// * `astrometric`: geocentric astrometric RA/Dec (light time only, ICRF) of
///   every moon, Mars, Uranus (799) and the Jupiter, Saturn and Neptune
///   system barycentres at 10 TT epochs.
const HORIZONS: &str = include_str!("horizons.json");

fn horizons() -> serde_json::Value {
    serde_json::from_str(HORIZONS).unwrap()
}

/// The planet's closest approach to the Earth in AU, to turn a km error into
/// the largest angle it can subtend.
fn closest_approach_au(satellite: Satellite) -> f64 {
    match satellite.naif_id() / 100 {
        4 => 0.37,
        5 => 3.95,
        6 => 8.0,
        7 => 17.3,
        _ => 28.8,
    }
}

/// Per-moon bars in arcsec at closest approach, about 1.2× the worst case of
/// the moons in each group on the Horizons grid (Mimas 2.43, Iapetus 1.44,
/// Ganymede 0.49, Enceladus 0.30, and 0.20 or less for the rest).
fn planetocentric_bar(satellite: Satellite) -> f64 {
    match satellite {
        Satellite::Mimas => 2.9,
        Satellite::Iapetus => 1.75,
        Satellite::Europa | Satellite::Ganymede => 0.6,
        Satellite::Callisto | Satellite::Enceladus | Satellite::Tethys => 0.36,
        _ => 0.25,
    }
}

const ARCSEC_PER_RAD: f64 = 206_264.806_247_096_36;

#[test]
fn planetocentric_matches_horizons_2000_2050() {
    let truth = horizons();
    let mut failures = Vec::new();
    for satellite in Satellite::ALL {
        let rows = truth["planetocentric"]["moons"][satellite.naif_id().to_string()]
            .as_array()
            .unwrap();
        assert!(rows.len() >= 60, "{satellite:?}: {} rows", rows.len());
        let (mut worst_km, mut worst_jd) = (0.0_f64, 0.0);
        for row in rows {
            let row: Vec<f64> = row
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            let ours = planetocentric_km(satellite, row[0]).unwrap();
            let error = (ours - Vector3::new(row[1], row[2], row[3])).norm();
            if error > worst_km {
                (worst_km, worst_jd) = (error, row[0]);
            }
        }
        let arcsec = worst_km / (closest_approach_au(satellite) * AU_KM) * ARCSEC_PER_RAD;
        let bar = planetocentric_bar(satellite);
        println!("{satellite:>10?}: worst {worst_km:8.1} km = {arcsec:.3}\" at TDB {worst_jd} (bar {bar}\")");
        if arcsec >= bar {
            failures.push(format!("{satellite:?} {arcsec:.3}\" (bar {bar}\")"));
        }
    }
    assert!(failures.is_empty(), "over bar: {failures:?}");
}

/// Unit vector of an RA/Dec pair in degrees.
fn unit_radec(ra: f64, dec: f64) -> Vector3<f64> {
    let (sr, cr) = ra.to_radians().sin_cos();
    let (sd, cd) = dec.to_radians().sin_cos();
    Vector3::new(cd * cr, cd * sr, sd)
}

/// Geocentric astrometric direction of `name` through `observe`.
fn astrometric(eph: &mut AnalyticEphemeris, name: &str, tt_jd: f64) -> Vector3<f64> {
    let t = Timescale::default().tt_jd(tt_jd, None);
    let earth = eph.body_at("earth", &t).unwrap();
    let (ra, dec, _) = earth.observe(name, eph, &t).unwrap().radec(None);
    unit_radec(ra * 15.0, dec)
}

/// The moon's astrometric offset from its primary, end to end through
/// `observe` (light time, the reflex, frames), against the same offset from
/// Horizons. Taking the difference removes the VSOP87E error of the primary.
#[test]
fn astrometric_offset_from_primary_matches_horizons() {
    let truth = horizons();
    let jds: Vec<f64> = truth["astrometric"]["tt_jd"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let bodies = &truth["astrometric"]["bodies"];
    let radec = |id: i32, i: usize| {
        let row = bodies[id.to_string()][i].as_array().unwrap();
        unit_radec(row[0].as_f64().unwrap(), row[1].as_f64().unwrap())
    };
    let mut eph = AnalyticEphemeris::new();
    let mut failures = Vec::new();
    for satellite in Satellite::ALL {
        // Horizons' Uranus barycentre (7) drifts from its Uranus (799), which
        // its moons are consistent with, by 0.25" (3,400 km) by 2046, far
        // more than the 20 km reflex. Uranus's reflex is below 0.002", so its
        // moons are taken against 799; the other systems against their
        // barycentres, which tests the reflex too.
        let (ours_primary, theirs_primary) = match satellite.primary() {
            AnalyticBody::Mars => ("mars", 499),
            AnalyticBody::Jupiter => ("jupiter barycenter", 5),
            AnalyticBody::Saturn => ("saturn barycenter", 6),
            AnalyticBody::Uranus => ("uranus barycenter", 799),
            _ => ("neptune barycenter", 8),
        };
        let mut worst = 0.0_f64;
        for (i, &jd) in jds.iter().enumerate() {
            let ours = astrometric(&mut eph, &satellite.naif_id().to_string(), jd)
                - astrometric(&mut eph, ours_primary, jd);
            let theirs = radec(satellite.naif_id(), i) - radec(theirs_primary, i);
            worst = worst.max((ours - theirs).norm() * ARCSEC_PER_RAD);
        }
        // Seen from the actual distance the error is below its bar at
        // closest approach; 0.05" covers the primary's own light-time slip.
        let bar = planetocentric_bar(satellite) + 0.05;
        println!("{satellite:>10?}: worst offset error {worst:.3}\" (bar {bar}\")");
        if worst >= bar {
            failures.push(format!("{satellite:?} {worst:.3}\" (bar {bar}\")"));
        }
    }
    assert!(failures.is_empty(), "over bar: {failures:?}");
}

#[test]
fn outside_2000_2050_is_an_error() {
    let ts = Timescale::default();
    let mut eph = AnalyticEphemeris::new();
    for jd in [
        VALID_FROM_JD - 1.0,
        VALID_TO_JD + 1.0,
        2_415_020.5,
        2_488_069.5,
    ] {
        for satellite in Satellite::ALL {
            assert!(
                matches!(
                    planetocentric_km(satellite, jd),
                    Err(JplephemError::OutOfRangeError { .. })
                ),
                "{satellite:?} at {jd}"
            );
            let body = AnalyticBody::Satellite(satellite);
            assert!(eph.position_km(&body, jd).is_err());
            assert!(eph.state_km(&body, jd).is_err());
        }
        let t = ts.tdb_jd(jd);
        let earth = eph.body_at("earth", &t).unwrap();
        assert!(earth.observe("io", &mut eph, &t).is_err(), "io at {jd}");
        assert!(earth.observe("jupiter barycenter", &mut eph, &t).is_ok());
    }
    for jd in [VALID_FROM_JD, VALID_TO_JD] {
        assert!(planetocentric_km(Satellite::Titan, jd).is_ok());
    }
}

#[test]
fn moons_resolve_by_name_and_naif_id() {
    let eph = AnalyticEphemeris::new();
    for (name, id, satellite) in [
        ("phobos", 401, Satellite::Phobos),
        ("io", 501, Satellite::Io),
        ("Callisto", 504, Satellite::Callisto),
        ("titan", 606, Satellite::Titan),
        ("iapetus", 608, Satellite::Iapetus),
        ("miranda", 705, Satellite::Miranda),
        ("triton", 801, Satellite::Triton),
        ("601", 601, Satellite::Mimas),
    ] {
        assert_eq!(
            eph.resolve(name).unwrap(),
            (id, AnalyticBody::Satellite(satellite)),
            "{name}"
        );
    }
    for (i, satellite) in Satellite::ALL.into_iter().enumerate() {
        assert_eq!(MOONS[i].satellite, satellite);
        assert_eq!(
            Satellite::from_naif_id(satellite.naif_id()),
            Some(satellite)
        );
        assert_eq!(
            eph.resolve(satellite.name()).unwrap(),
            (satellite.naif_id(), AnalyticBody::Satellite(satellite))
        );
    }
    // Hyperion and the planet centres are not modelled.
    assert!(eph.resolve("hyperion").is_err());
    assert!(eph.resolve("jupiter").is_err());
}

#[test]
fn state_matches_position_and_its_rate() {
    let mut eph = AnalyticEphemeris::new();
    let jd = 2_461_000.25;
    let h = 2e-5;
    for satellite in Satellite::ALL {
        let body = AnalyticBody::Satellite(satellite);
        let (p, v) = eph.state_km(&body, jd).unwrap();
        assert_eq!(p, eph.position_km(&body, jd).unwrap());
        // Relative to the primary, so the check is on the moon's own rate.
        let primary = satellite.primary();
        let (_, primary_v) = eph.state_km(&primary, jd).unwrap();
        let relative = |eph: &mut AnalyticEphemeris, jd: f64| {
            eph.position_km(&body, jd).unwrap() - eph.position_km(&primary, jd).unwrap()
        };
        let (before, after) = (jd - h, jd + h);
        let rate =
            (relative(&mut eph, after) - relative(&mut eph, before)) / ((after - before) * DAY_S);
        let error = (v - primary_v - rate).norm();
        assert!(
            error < 1e-5,
            "{satellite:?}: velocity off its position rate by {error} km/s"
        );
    }
}

/// The planet's reflex: the system's moons, GM-weighted, sum to the
/// barycentre, and Titan's reflex on Saturn is a few hundred km.
#[test]
fn reflex_places_the_planet_centre() {
    let jd = 2_461_000.25;
    let titan = planetocentric_km(Satellite::Titan, jd).unwrap();
    let from_barycentre = from_primary_km(Satellite::Titan, jd);
    let reflex = (titan - from_barycentre).norm();
    assert!(
        (200.0..400.0).contains(&reflex),
        "Saturn reflex {reflex} km"
    );
    assert_eq!(
        from_primary_km(Satellite::Phobos, jd),
        planetocentric_km(Satellite::Phobos, jd).unwrap()
    );
}
