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
