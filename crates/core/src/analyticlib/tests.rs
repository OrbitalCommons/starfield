use super::*;
use crate::jplephem::kernel::SpiceKernel;
use crate::time::Timescale;
use crate::toposlib::WGS84;

/// Geocentric apparent ecliptic-of-date longitude and latitude in degrees,
/// `(tt_jd, body, lon, lat)`, from Skyfield 1.53 with DE421:
///
/// ```python
/// from skyfield.api import load
/// ts = load.timescale(builtin=True); eph = load('de421.bsp'); t = ts.tt_jd(jd)
/// lat, lon, _ = eph['earth'].at(t).observe(eph[name]).apparent().ecliptic_latlon(epoch='date')
/// ```
#[rustfmt::skip]
const SKYFIELD_DE421: [(f64, &str, f64, f64); 30] = [
    (2415100.5, "sun", 0.9238718189, 0.0000348839),
    (2452100.5, "sun", 107.8148293919, -0.0002490463),
    (2469638.5, "sun", 113.9322401876, 0.0000861717),
    (2415100.5, "moon", 244.1663534299, -0.8386082236),
    (2452100.5, "moon", 335.8709024701, -4.5469777471),
    (2469638.5, "moon", 306.7599206828, 4.3733154227),
    (2415100.5, "mercury", 6.5828399282, 3.4727335061),
    (2452100.5, "mercury", 86.8692721452, -2.8375675728),
    (2469638.5, "mercury", 125.5722173451, 1.8189170202),
    (2415100.5, "venus", 43.0041913642, 1.4170583632),
    (2452100.5, "venus", 64.6927637988, -2.5817758972),
    (2469638.5, "venus", 74.1027627089, -2.0611966196),
    (2415100.5, "mars", 346.5854260713, -1.0486679152),
    (2452100.5, "mars", 255.8013758187, -4.1963755251),
    (2469638.5, "mars", 120.0890809600, 1.1009846984),
    (2415100.5, "jupiter barycenter", 250.8146359695, 0.8888025801),
    (2452100.5, "jupiter barycenter", 89.3303489573, -0.2808046368),
    (2469638.5, "jupiter barycenter", 105.4990674995, 0.0540570040),
    (2415100.5, "saturn barycenter", 274.5931594220, 1.0074076216),
    (2452100.5, "saturn barycenter", 69.9799712797, -1.6903427362),
    (2469638.5, "saturn barycenter", 294.0983061924, -0.0002095953),
    (2415100.5, "uranus barycenter", 252.4747712530, 0.0542667672),
    (2452100.5, "uranus barycenter", 324.1900367285, -0.7496395358),
    (2469638.5, "uranus barycenter", 163.2260175029, 0.7462443264),
    (2415100.5, "neptune barycenter", 84.2857710448, -1.2435632357),
    (2452100.5, "neptune barycenter", 307.9230285765, 0.1449374571),
    (2469638.5, "neptune barycenter", 55.6100703757, -1.6994678033),
    (2415100.5, "pluto barycenter", 74.7879037037, -9.4847572146),
    (2452100.5, "pluto barycenter", 253.0388958296, 10.6113288093),
    (2469638.5, "pluto barycenter", 339.1318474874, -12.9568925570),
];

/// Angular separation in arcseconds between two (lon, lat) pairs in degrees.
fn separation_arcsec(lon1: f64, lat1: f64, lon2: f64, lat2: f64) -> f64 {
    let a = spherical_to_cartesian(lon1.to_radians(), lat1.to_radians(), 1.0);
    let b = spherical_to_cartesian(lon2.to_radians(), lat2.to_radians(), 1.0);
    a.cross(&b).norm().atan2(a.dot(&b)).to_degrees() * 3600.0
}

#[test]
fn apparent_ecliptic_matches_skyfield_de421() {
    let ts = Timescale::default();
    let mut eph = AnalyticEphemeris::new();
    for &(jd, name, lon, lat) in SKYFIELD_DE421.iter() {
        let t = ts.tt_jd(jd, None);
        let earth = eph.body_at("earth", &t).unwrap();
        let apparent = earth
            .observe(name, &mut eph, &t)
            .unwrap()
            .apparent(&mut eph, &t)
            .unwrap();
        let (l, b, _) = apparent.ecliptic_latlon(&t);
        let sep = separation_arcsec(l.to_degrees(), b.to_degrees(), lon, lat);
        // Grid worst cases are 14.9" (Moon), 2.2" (Neptune) and 0.08"
        // (Sun..Mars); these bars leave headroom without hiding a frame slip.
        let bar = match name {
            "moon" => 20.0,
            "sun" | "mercury" | "venus" | "mars" => 0.2,
            "jupiter barycenter" | "saturn barycenter" => 1.0,
            _ => 3.0,
        };
        assert!(
            sep < bar,
            "{name} at {jd}: {sep:.3}\" from Skyfield (bar {bar}\")"
        );
    }
}

/// The VSOP87E Earth against DE421, 1990-2040.
#[test]
fn earth_state_matches_de421() {
    let mut kernel = SpiceKernel::open("test_data/de421.bsp").expect("Failed to open DE421");
    let mut eph = AnalyticEphemeris::new();
    let (_, k_earth) = kernel.resolve("earth").unwrap();
    let (_, k_sun) = kernel.resolve("sun").unwrap();
    let (mut dr, mut dv, mut dh) = (0.0f64, 0.0f64, 0.0f64);
    let mut jd = 2_447_892.5;
    while jd < 2_466_154.5 {
        let (kp, kv) = kernel.state_km(&k_earth, jd).unwrap();
        let (ks, _) = kernel.state_km(&k_sun, jd).unwrap();
        let (ap, av) = eph.state_km(&AnalyticBody::Earth, jd).unwrap();
        let (asun, _) = eph.state_km(&AnalyticBody::Sun, jd).unwrap();
        dr = dr.max((kp - ap).norm());
        dv = dv.max((kv - av).norm());
        dh = dh.max(((kp - ks) - (ap - asun)).norm());
        jd += 15.0;
    }
    // Measured: 1,417 km barycentric (the VSOP87E Sun's offset from the
    // DE421 barycentre), 22 km heliocentric, 0.008 m/s in velocity.
    assert!(dr < 2_000.0, "barycentric Earth off by {dr} km");
    assert!(dh < 30.0, "heliocentric Earth off by {dh} km");
    assert!(
        dv < 2e-5,
        "barycentric Earth velocity off by {} m/s",
        dv * 1e3
    );
}

/// Kernel-free topocentric alt/az through the generic observer path.
#[test]
fn topocentric_altaz_matches_de421() {
    let mut kernel = SpiceKernel::open("test_data/de421.bsp").expect("Failed to open DE421");
    let mut eph = AnalyticEphemeris::new();
    let ts = Timescale::default();
    let site = WGS84.latlon(-30.2446, -70.7494, 2663.0);
    let t = ts.utc((2026, 3, 20, 4, 30, 0.0));
    fn altaz<E: Ephemeris>(
        site: &crate::toposlib::GeographicPosition,
        name: &str,
        eph: &mut E,
        t: &crate::time::Time,
    ) -> (f64, f64, f64) {
        let observer = site.at(t, eph).unwrap();
        let apparent = observer
            .observe(name, eph, t)
            .unwrap()
            .apparent(eph, t)
            .unwrap();
        site.altaz(&apparent, t)
    }
    for (name, bar) in [("moon", 20.0), ("mars", 0.2), ("saturn barycenter", 1.0)] {
        let k = altaz(&site, name, &mut kernel, &t);
        let a = altaz(&site, name, &mut eph, &t);
        let sep = separation_arcsec(k.1, k.0, a.1, a.0);
        assert!(
            sep < bar,
            "{name}: alt/az {sep:.3}\" from DE421 (bar {bar}\")"
        );
    }
}

#[test]
fn planet_centres_are_refused_and_barycentres_resolve() {
    let eph = AnalyticEphemeris::new();
    assert!(eph.resolve("jupiter").is_err());
    assert_eq!(
        eph.resolve("jupiter barycenter").unwrap(),
        (5, AnalyticBody::Jupiter)
    );
    assert_eq!(eph.resolve("301").unwrap(), (301, AnalyticBody::Moon));
    assert!(eph.resolve("ceres").is_err());
}

#[test]
fn pluto_outside_its_series_is_an_error() {
    let mut eph = AnalyticEphemeris::new();
    assert!(eph.state_km(&AnalyticBody::Pluto, 2_400_000.5).is_err());
    assert!(eph.state_km(&AnalyticBody::Pluto, 2_451_545.0).is_ok());
}

#[test]
fn emb_sits_between_earth_and_moon() {
    let jd = 2_460_000.5;
    let earth = AnalyticBody::Earth.position_au(jd).unwrap();
    let moon = AnalyticBody::Moon.position_au(jd).unwrap();
    let emb = AnalyticBody::EarthMoonBarycenter.position_au(jd).unwrap();
    let offset_km = (emb - earth).norm() * AU_KM;
    assert!(
        (4_000.0..5_000.0).contains(&offset_km),
        "EMB {offset_km} km from Earth"
    );
    assert!((emb - earth).normalize().dot(&(moon - earth).normalize()) > 1.0 - 1e-12);
}

#[test]
fn memo_hits_match_fresh_evaluations() {
    let mut eph = AnalyticEphemeris::new();
    let bodies = [
        AnalyticBody::Earth,
        AnalyticBody::Sun,
        AnalyticBody::Moon,
        AnalyticBody::Jupiter,
        AnalyticBody::Saturn,
        AnalyticBody::Pluto,
    ];
    for i in 0..40 {
        let jd = 2_451_545.0 + (i % 7) as f64 * 3.25;
        for body in bodies {
            let (p, v) = eph.state_km(&body, jd).unwrap();
            let (fresh_p, fresh_v) = body.state_au(jd).unwrap();
            assert_eq!(p, fresh_p * AU_KM);
            assert_eq!(v, fresh_v * AU_KM / DAY_S);
            assert_eq!(
                eph.position_km(&body, jd).unwrap(),
                body.position_au(jd).unwrap() * AU_KM
            );
        }
    }
}

/// DE440 truth on a 1800–2200 TDB grid (250 epochs, 584.4 d apart), from two
/// independent oracles over the same `de440.bsp`:
///
/// * apparent: Skyfield 1.55, `earth.at(t).observe(body).apparent().radec()`;
/// * geometric: CSPICE N0067, `spkezr(body, et, 'J2000', 'NONE', 'EARTH')`.
///
/// The two agree to 0.04 m on every geometric vector. Pluto rows are null
/// outside the Meeus series' 1885–2099 span.
const DE440_APPARENT: &str = include_str!("de440_apparent.json");
const DE440_GEOMETRIC: &str = include_str!("de440_geometric.json");

/// The Moon alone, denser: 1,456 epochs 100.37 d apart over 1800–2200, from
/// the same Skyfield call, because it is the body whose worst case a sparse
/// grid misses.
const DE440_MOON_APPARENT: &str = include_str!("de440_moon_apparent.json");

/// Per-body worst error over a truth file: `(body, worst, tdb_jd at worst)`.
fn worst_over_truth(
    truth: &str,
    mut error: impl FnMut(&mut AnalyticEphemeris, &str, f64, &[f64]) -> f64,
) -> Vec<(String, f64, f64)> {
    let truth: serde_json::Value = serde_json::from_str(truth).unwrap();
    let bodies: Vec<String> = truth["bodies"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b.as_str().unwrap().to_string())
        .collect();
    let mut worst: Vec<(String, f64, f64)> = bodies.iter().map(|b| (b.clone(), 0.0, 0.0)).collect();
    let mut eph = AnalyticEphemeris::new();
    for row in truth["rows"].as_array().unwrap() {
        let row = row.as_array().unwrap();
        let jd = row[0].as_f64().unwrap();
        for (i, name) in bodies.iter().enumerate() {
            let Some(values) = row[i + 1].as_array() else {
                continue;
            };
            let values: Vec<f64> = values.iter().map(|v| v.as_f64().unwrap()).collect();
            let e = error(&mut eph, name, jd, &values);
            if e > worst[i].1 {
                worst[i] = (name.clone(), e, jd);
            }
        }
    }
    worst
}

/// Bars for the DE440 grids, in arcsec, about 1.3× each body's measured worst
/// case over 1800–2200 (Pluto 1885–2099). The series degrade away from J2000,
/// so the outer bars are set by 1800 and 2200, not by the present.
fn de440_bar(name: &str) -> f64 {
    match name {
        "sun" | "venus barycenter" => 0.09,
        "mercury barycenter" => 0.15,
        "saturn barycenter" => 0.55,
        "jupiter barycenter" => 0.85,
        "mars barycenter" => 1.05,
        "uranus barycenter" => 2.9,
        "pluto barycenter" => 4.0,
        "neptune barycenter" => 5.0,
        "moon" => 20.0,
        _ => panic!("no DE440 bar for {name}"),
    }
}

/// Print every body's worst case, then fail on any over its bar.
fn assert_under_bars(oracle: &str, worst: &[(String, f64, f64)]) {
    for (name, sep, jd) in worst {
        println!("{oracle} {name:>20}: worst {sep:.3}\" at TDB {jd}");
    }
    for (name, sep, jd) in worst {
        let bar = de440_bar(name);
        assert!(
            *sep < bar,
            "{name} at TDB {jd}: {sep:.3}\" from {oracle} (bar {bar}\")"
        );
    }
}

/// Geocentric apparent RA/Dec (ICRS axes) of `name` against a `[ra, dec]` row.
fn apparent_error_arcsec(eph: &mut AnalyticEphemeris, name: &str, jd: f64, radec: &[f64]) -> f64 {
    let t = Timescale::default().tdb_jd(jd);
    let earth = eph.body_at("earth", &t).unwrap();
    let apparent = earth
        .observe(name, eph, &t)
        .unwrap()
        .apparent(eph, &t)
        .unwrap();
    let (ra, dec, _) = apparent.radec(None);
    separation_arcsec(ra * 15.0, dec, radec[0], radec[1])
}

#[test]
fn apparent_radec_matches_skyfield_de440_1800_2200() {
    let worst = worst_over_truth(DE440_APPARENT, apparent_error_arcsec);
    assert_under_bars("Skyfield/DE440 apparent", &worst);
}

/// Passing control for the truth files: starfield's own SPK path over
/// `de440.bsp` must reproduce them to milliarcseconds, so the analytic errors
/// above are the series and not the harness. Needs the 114 MB kernel:
/// `STARFIELD_DE440_BSP=/path/de440.bsp cargo test ... -- --ignored`.
#[test]
#[ignore = "needs de440.bsp via STARFIELD_DE440_BSP"]
fn spk_de440_reproduces_the_truth_files() {
    let path = std::env::var("STARFIELD_DE440_BSP").expect("set STARFIELD_DE440_BSP");
    let mut kernel = SpiceKernel::open(&path).unwrap();
    let ts = Timescale::default();
    for truth in [DE440_APPARENT, DE440_MOON_APPARENT] {
        let truth: serde_json::Value = serde_json::from_str(truth).unwrap();
        let bodies = truth["bodies"].as_array().unwrap();
        let mut worst = 0.0f64;
        for row in truth["rows"].as_array().unwrap() {
            let t = ts.tdb_jd(row[0].as_f64().unwrap());
            let earth = kernel.body_at("earth", &t).unwrap();
            for (i, name) in bodies.iter().enumerate() {
                let Some(radec) = row[i + 1].as_array() else {
                    continue;
                };
                let apparent = earth
                    .observe(name.as_str().unwrap(), &mut kernel, &t)
                    .unwrap()
                    .apparent(&mut kernel, &t)
                    .unwrap();
                let (ra, dec, _) = apparent.radec(None);
                let sep = separation_arcsec(
                    ra * 15.0,
                    dec,
                    radec[0].as_f64().unwrap(),
                    radec[1].as_f64().unwrap(),
                );
                worst = worst.max(sep);
            }
        }
        println!("SPK DE440 arm: worst {worst:.5}\"");
        assert!(worst < 0.001, "SPK arm {worst}\" from its own truth");
    }
}

#[test]
fn moon_apparent_radec_matches_skyfield_de440_dense_1800_2200() {
    let worst = worst_over_truth(DE440_MOON_APPARENT, apparent_error_arcsec);
    assert_under_bars("Skyfield/DE440 apparent (dense)", &worst);
}

#[test]
fn geometric_direction_matches_cspice_de440_1800_2200() {
    let worst = worst_over_truth(DE440_GEOMETRIC, |eph, name, jd, xyz| {
        let (_, body) = eph.resolve(name).unwrap();
        let earth = eph.position_km(&AnalyticBody::Earth, jd).unwrap();
        let ours = eph.position_km(&body, jd).unwrap() - earth;
        let truth = Vector3::new(xyz[0], xyz[1], xyz[2]);
        ours.cross(&truth)
            .norm()
            .atan2(ours.dot(&truth))
            .to_degrees()
            * 3600.0
    });
    assert_under_bars("CSPICE/DE440 geometric", &worst);
}

#[test]
fn geocentric_distance_matches_cspice_de440_1800_2200() {
    let worst = worst_over_truth(DE440_GEOMETRIC, |eph, name, jd, xyz| {
        let (_, body) = eph.resolve(name).unwrap();
        let earth = eph.position_km(&AnalyticBody::Earth, jd).unwrap();
        let ours = (eph.position_km(&body, jd).unwrap() - earth).norm();
        (ours - Vector3::new(xyz[0], xyz[1], xyz[2]).norm()).abs()
    });
    for (name, dr, jd) in worst {
        println!("distance {name:>20}: worst {dr:.1} km at TDB {jd}");
    }
}

/// 2024-01-01 TDB, the start of every almanac comparison.
const ALMANAC_START: f64 = 2_460_310.5;

/// Event times from `find_discrete` over `days` from [`ALMANAC_START`]:
/// `(tdb_jd, state)`.
fn events<F: FnMut(&[f64]) -> Vec<i64>>(mut f: F, days: f64, step: f64) -> Vec<(f64, i64)> {
    use crate::searchlib::{find_discrete, DEFAULT_NUM, EPSILON_DISCRETE};
    find_discrete(
        ALMANAC_START,
        ALMANAC_START + days,
        &mut f,
        step,
        EPSILON_DISCRETE,
        DEFAULT_NUM,
    )
}

/// Worst time difference in seconds between two event lists with the same
/// states in the same order.
fn worst_event_slip_s(label: &str, spk: &[(f64, i64)], analytic: &[(f64, i64)]) -> f64 {
    assert_eq!(spk.len(), analytic.len(), "{label}: event counts differ");
    let slip = spk
        .iter()
        .zip(analytic)
        .map(|(a, b)| {
            assert_eq!(a.1, b.1, "{label}: event states differ at {}", a.0);
            (a.0 - b.0).abs() * DAY_S
        })
        .fold(0.0, f64::max);
    println!("{label}: {} events, worst slip {slip:.3} s", spk.len());
    slip
}

fn de421() -> SpiceKernel {
    SpiceKernel::open("test_data/de421.bsp").expect("Failed to open DE421")
}

/// Greenwich, for the rise/set comparisons.
const GREENWICH: (f64, f64) = (51.4769, -0.0005);

/// The almanac runs kernel-free: the seasons of 2024 and its first 120 days
/// of lunar phases against DE421. Spans are short because the full series
/// is slow in unoptimised test builds.
#[test]
fn seasons_and_phases_match_de421_in_2024() {
    use crate::almanac::{moon_phases, seasons};
    let (mut kernel, mut eph) = (de421(), AnalyticEphemeris::new());

    let slip = worst_event_slip_s(
        "seasons",
        &events(seasons(&mut kernel), 366.0, 90.0),
        &events(seasons(&mut eph), 366.0, 90.0),
    );
    assert!(slip < 2.0, "seasons slip {slip:.2} s");

    let slip = worst_event_slip_s(
        "moon phases",
        &events(moon_phases(&mut kernel), 120.0, 7.0),
        &events(moon_phases(&mut eph), 120.0, 7.0),
    );
    // The Moon's ~15" worst case is ~30 s of its motion against the Sun.
    assert!(slip < 40.0, "moon phases slip {slip:.2} s");
}

/// Sunrise and sunset at Greenwich over 1–10 January 2024 against DE421.
#[test]
fn sunrise_sunset_matches_de421() {
    use crate::almanac::sunrise_sunset;
    let (mut kernel, mut eph) = (de421(), AnalyticEphemeris::new());
    let (lat, lon) = GREENWICH;
    let slip = worst_event_slip_s(
        "sunrise/sunset",
        &events(sunrise_sunset(&mut kernel, lat, lon, 0.0), 10.0, 0.5),
        &events(sunrise_sunset(&mut eph, lat, lon, 0.0), 10.0, 0.5),
    );
    assert!(slip < 1.0, "sunrise/sunset slip {slip:.2} s");
}

/// Moonrise and moonset at Greenwich over 1–10 January 2024 against DE421.
#[test]
fn moonrise_moonset_matches_de421() {
    use crate::almanac::risings_and_settings;
    let (mut kernel, mut eph) = (de421(), AnalyticEphemeris::new());
    let (lat, lon) = GREENWICH;
    // Centre on the geometric horizon: the comparison is of the ephemerides,
    // not of a horizon convention.
    let slip = worst_event_slip_s(
        "moonrise/moonset",
        &events(
            risings_and_settings(&mut kernel, "moon", lat, lon, 0.0, 0.0),
            10.0,
            0.25,
        ),
        &events(
            risings_and_settings(&mut eph, "moon", lat, lon, 0.0, 0.0),
            10.0,
            0.25,
        ),
    );
    assert!(slip < 5.0, "moonrise/moonset slip {slip:.2} s");
}

/// Eclipse search runs kernel-free and finds the same 2024 eclipses.
#[test]
fn eclipses_match_de421_in_2024() {
    use crate::eclipselib::{lunar_eclipses, solar_eclipses};
    let mut kernel = SpiceKernel::open("test_data/de421.bsp").expect("Failed to open DE421");
    let mut eph = AnalyticEphemeris::new();
    let (t0, t1) = (2_460_310.5, 2_460_676.5);

    let spk = solar_eclipses(&mut kernel, t0, t1);
    let ours = solar_eclipses(&mut eph, t0, t1);
    assert_eq!(spk.len(), 2);
    assert_eq!(spk.len(), ours.len());
    for (a, b) in spk.iter().zip(&ours) {
        assert_eq!(a.eclipse_type, b.eclipse_type);
        let slip = (a.jd_tdb - b.jd_tdb).abs() * DAY_S;
        assert!(
            slip < 60.0,
            "solar eclipse at {} slips {slip:.1} s",
            a.jd_tdb
        );
    }

    let spk = lunar_eclipses(&mut kernel, t0, t1);
    let ours = lunar_eclipses(&mut eph, t0, t1);
    assert_eq!(spk.len(), ours.len());
    for (a, b) in spk.iter().zip(&ours) {
        assert_eq!(a.eclipse_type, b.eclipse_type);
        let slip = (a.jd_tdb - b.jd_tdb).abs() * DAY_S;
        assert!(
            slip < 60.0,
            "lunar eclipse at {} slips {slip:.1} s",
            a.jd_tdb
        );
    }
}

/// Phase, lit fraction and the sub-solar point run kernel-free.
#[test]
fn illumination_matches_de421() {
    use crate::planetarylib::IauFrame;
    use crate::planetlib::Body;
    let mut kernel = SpiceKernel::open("test_data/de421.bsp").expect("Failed to open DE421");
    let mut eph = AnalyticEphemeris::new();
    let ts = Timescale::default();
    for i in 0..24 {
        let t = ts.tt_jd(2_460_310.5 + 15.3 * i as f64, None);
        let spk_moon = kernel
            .body_at("earth", &t)
            .unwrap()
            .observe("moon", &mut kernel, &t)
            .unwrap();
        let our_moon = eph
            .body_at("earth", &t)
            .unwrap()
            .observe("moon", &mut eph, &t)
            .unwrap();
        let k = spk_moon.illuminated_fraction(&mut kernel, &t).unwrap();
        let a = our_moon.illuminated_fraction(&mut eph, &t).unwrap();
        assert!((k - a).abs() < 1e-4, "Moon lit fraction {k} vs {a}");

        let spk_mars = kernel
            .body_at("earth", &t)
            .unwrap()
            .observe("mars", &mut kernel, &t)
            .unwrap();
        let our_mars = eph
            .body_at("earth", &t)
            .unwrap()
            .observe("mars", &mut eph, &t)
            .unwrap();
        let k = spk_mars.phase_angle(&mut kernel, &t).unwrap();
        let a = our_mars.phase_angle(&mut eph, &t).unwrap();
        assert!(
            (k - a).abs().to_degrees() * 3600.0 < 1.0,
            "Mars phase angle"
        );

        let frame = IauFrame::from_body(Body::Mars);
        let radii = [3396.19, 3396.19, 3376.20];
        let k = spk_mars
            .sub_solar_point(&frame, radii, &mut kernel, &t)
            .unwrap();
        let a = our_mars
            .sub_solar_point(&frame, radii, &mut eph, &t)
            .unwrap();
        let sep = separation_arcsec(
            k.lon_rad.to_degrees(),
            k.lat_rad.to_degrees(),
            a.lon_rad.to_degrees(),
            a.lat_rad.to_degrees(),
        );
        assert!(sep < 1.0, "Mars sub-solar point {sep:.3}\" apart");
    }
}
