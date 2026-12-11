//! Python comparison tests for SGP4 satellite tracking
//!
//! Validates Rust SGP4 propagation, the TEME→GCRS transformation and the
//! topocentric look against Python Skyfield, across LEO, MEO, GEO and Molniya
//! orbits with epochs from 2006 to 2026 (precession since J2000 is what
//! exposes a wrong TEME rotation, so recent epochs matter).

#[cfg(test)]
mod tests {
    use crate::constants::{AU_KM, DAY_S};
    use crate::pybridge::bridge::PyRustBridge;
    use crate::pybridge::helpers::PythonResult;
    use crate::sgp4lib::{teme, EarthSatellite, SatelliteEvent};
    use crate::time::Timescale;
    use crate::toposlib::WGS84;
    use nalgebra::Vector3;
    use serde_json::Value;

    /// (name, line1, line2)
    const TLES: [(&str, &str, &str); 5] = [
        (
            "ISS 2008",
            "1 25544U 98067A   08264.51782528 -.00002182  00000-0 -11606-4 0  2927",
            "2 25544  51.6416 247.4627 0006703 130.5360 325.0288 15.72125391563537",
        ),
        (
            "MOLNIYA 2-14 (SGP4-VER)",
            "1 08195U 75081A   06176.33215444  .00000099  00000-0  11873-3 0   813",
            "2 08195  64.1586 279.0717 6877146 264.7651  20.2257  2.00491383225656",
        ),
        (
            "ISS 2026",
            "1 25544U 98067A   26343.84114907  .00007229  00000-0  13536-3 0  9993",
            "2 25544  51.6298 150.7633 0007239 112.8990 247.2764 15.49809537598981",
        ),
        (
            "GPS BIIR-5 2026",
            "1 26407U 00040A   26343.80653601  .00000062  00000-0  00000+0 0  9997",
            "2 26407  54.8214 208.1934 0113487 305.6034  61.4621  2.00559418193475",
        ),
        (
            "ABS-6 GEO 2026",
            "1 25924U 99053A   26343.91734897 -.00000102  00000-0  00000+0 0  9997",
            "2 25924   0.0132  35.0233 0002967 192.8076 340.0887  1.00272696 99600",
        ),
    ];

    /// Offsets from the TLE epoch, in days, at which states are compared.
    const OFFSETS: [f64; 3] = [0.0, 0.3, 1.0];

    /// 1 m, in km
    const POS_TOL_KM: f64 = 1e-3;
    /// 1 mm/s, in km/s
    const VEL_TOL_KMS: f64 = 1e-6;

    fn run_json(bridge: &PyRustBridge, code: &str) -> Value {
        let raw = bridge
            .run_py_to_json(code)
            .expect("Failed to run Python code");
        match PythonResult::try_from(raw.as_str()).expect("Failed to parse Python result") {
            PythonResult::String(s) => serde_json::from_str(&s).expect("JSON parse failed"),
            other => panic!("Expected String result, got {:?}", other),
        }
    }

    fn v3(v: &Value) -> Vector3<f64> {
        Vector3::new(
            v[0].as_f64().unwrap(),
            v[1].as_f64().unwrap(),
            v[2].as_f64().unwrap(),
        )
    }

    fn tle_list_py() -> String {
        TLES.iter()
            .map(|(_, l1, l2)| format!("(\"{l1}\", \"{l2}\")"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Skyfield states for every TLE at every offset. The TT dates are taken
    /// from Skyfield and handed to Rust unchanged, so both sides propagate to
    /// the same instant.
    fn skyfield_states(bridge: &PyRustBridge) -> Vec<Value> {
        let offsets = OFFSETS.map(|d| d.to_string()).join(", ");
        let code = format!(
            r#"
import json
from skyfield.api import load, EarthSatellite
from skyfield.sgp4lib import TEME
ts = load.timescale()
out = []
for line1, line2 in [{tles}]:
    sat = EarthSatellite(line1, line2, None, ts)
    for offset in [{offsets}]:
        t = ts.tt_jd(sat.epoch.tt + offset)
        r, v, error = sat._position_and_velocity_TEME_km(t)
        g = sat.at(t)
        out.append(dict(
            epoch_tt=sat.epoch.tt, tt=t.tt,
            teme_r=list(r), teme_v=list(v),
            gcrs_r=list(g.position.km), gcrs_v=list(g.velocity.km_per_s),
            gcrs_to_teme=TEME.rotation_at(t).tolist(),
        ))
rust.collect_string(json.dumps(out))
"#,
            tles = tle_list_py(),
        );
        let states = run_json(bridge, &code);
        let states = states.as_array().unwrap().clone();
        assert_eq!(states.len(), TLES.len() * OFFSETS.len());
        states
    }

    /// Iterate (tle name, satellite, Skyfield state) over all compared cases.
    fn cases<'a>(
        states: &'a [Value],
        ts: &'a Timescale,
    ) -> impl Iterator<Item = (&'static str, EarthSatellite, &'a Value)> + 'a {
        states.iter().enumerate().map(move |(i, state)| {
            let (name, l1, l2) = TLES[i / OFFSETS.len()];
            let sat =
                EarthSatellite::from_tle(l1, l2, Some(name), ts).expect("Failed to parse TLE");
            (name, sat, state)
        })
    }

    #[test]
    fn test_tle_epoch_matches_skyfield() {
        let bridge = PyRustBridge::new().expect("Failed to create Python bridge");
        let ts = Timescale::default();
        let states = skyfield_states(&bridge);

        for (name, sat, state) in cases(&states, &ts) {
            let diff_s = (sat.epoch_jd() - state["epoch_tt"].as_f64().unwrap()).abs() * DAY_S;
            assert!(diff_s < 1e-4, "{name}: epoch differs by {diff_s} s");
        }
    }

    /// Raw SGP4 output must match Skyfield's, which uses WGS-72.
    #[test]
    fn test_teme_state_matches_skyfield() {
        let bridge = PyRustBridge::new().expect("Failed to create Python bridge");
        let ts = Timescale::default();
        let states = skyfield_states(&bridge);

        for (name, sat, state) in cases(&states, &ts) {
            let t = ts.tt_jd(state["tt"].as_f64().unwrap(), None);
            let (r, v) = sat.position_and_velocity_teme_km(&t).unwrap();
            let dr = (r - v3(&state["teme_r"])).norm();
            let dv = (v - v3(&state["teme_v"])).norm();
            assert!(
                dr < POS_TOL_KM,
                "{name} tt={}: TEME position off by {dr} km",
                t.tt()
            );
            assert!(
                dv < VEL_TOL_KMS,
                "{name} tt={}: TEME velocity off by {dv} km/s",
                t.tt()
            );
        }
    }

    #[test]
    fn test_gcrs_to_teme_matches_skyfield() {
        let bridge = PyRustBridge::new().expect("Failed to create Python bridge");
        let ts = Timescale::default();
        let states = skyfield_states(&bridge);

        for (name, _sat, state) in cases(&states, &ts) {
            let t = ts.tt_jd(state["tt"].as_f64().unwrap(), None);
            let rust = teme::gcrs_to_teme(&t);
            let rows = state["gcrs_to_teme"].as_array().unwrap();
            for (i, row) in rows.iter().enumerate() {
                let py = v3(row);
                for j in 0..3 {
                    let d = (rust[(i, j)] - py[j]).abs();
                    // 1e-10 rad is 20 µas: 4 mm at GEO radius
                    assert!(d < 1e-10, "{name}: gcrs_to_teme[{i},{j}] off by {d}");
                }
            }
            let back = teme::teme_to_gcrs(&t) * rust;
            assert!((back - nalgebra::Matrix3::identity()).norm() < 1e-14);
        }
    }

    #[test]
    fn test_gcrs_state_matches_skyfield() {
        let bridge = PyRustBridge::new().expect("Failed to create Python bridge");
        let ts = Timescale::default();
        let states = skyfield_states(&bridge);

        for (name, sat, state) in cases(&states, &ts) {
            let t = ts.tt_jd(state["tt"].as_f64().unwrap(), None);
            let pos = sat.at(&t).expect("Failed to propagate");
            let r = pos.position * AU_KM;
            let v = pos.velocity * AU_KM / DAY_S;
            let dr = (r - v3(&state["gcrs_r"])).norm();
            let dv = (v - v3(&state["gcrs_v"])).norm();
            assert!(
                dr < POS_TOL_KM,
                "{name} tt={}: GCRS position off by {dr} km",
                t.tt()
            );
            assert!(
                dv < VEL_TOL_KMS,
                "{name} tt={}: GCRS velocity off by {dv} km/s",
                t.tt()
            );
        }
    }

    /// Topocentric look from a ground station. Skyfield is given starfield's
    /// own delta-T so both sides rotate the Earth by the same UT1; starfield's
    /// default timescale has no IERS UT1 table.
    #[test]
    fn test_altaz_matches_skyfield() {
        let bridge = PyRustBridge::new().expect("Failed to create Python bridge");
        let ts = Timescale::default();
        let states = skyfield_states(&bridge);
        let observer = WGS84.latlon(40.8939, -83.8917, 244.0);

        for (name, sat, state) in cases(&states, &ts) {
            let (l1, l2) = (
                TLES.iter().find(|x| x.0 == name).unwrap().1,
                TLES.iter().find(|x| x.0 == name).unwrap().2,
            );
            let tt = state["tt"].as_f64().unwrap();
            let t = ts.tt_jd(tt, None);
            let py = run_json(
                &bridge,
                &format!(
                    r#"
import json
from skyfield.api import load, EarthSatellite, wgs84
ts = load.timescale(delta_t={delta_t})
sat = EarthSatellite("{l1}", "{l2}", None, ts)
observer = wgs84.latlon(40.8939, -83.8917, 244.0)
alt, az, distance = (sat - observer).at(ts.tt_jd({tt})).altaz()
rust.collect_string(json.dumps([alt.degrees, az.degrees, distance.km]))
"#,
                    delta_t = t.delta_t(),
                ),
            );

            let (alt, az, dist_au) = sat.altaz(&t, &observer).unwrap();
            let d_alt = (alt - py[0].as_f64().unwrap()).abs();
            let mut d_az = (az - py[1].as_f64().unwrap()).abs();
            if d_az > 180.0 {
                d_az = 360.0 - d_az;
            }
            let d_az = d_az * alt.to_radians().cos();
            let d_range = (dist_au * AU_KM - py[2].as_f64().unwrap()).abs();
            assert!(d_alt < 1e-5, "{name}: altitude off by {d_alt} deg");
            assert!(d_az < 1e-5, "{name}: azimuth off by {d_az} deg (on sky)");
            assert!(d_range < POS_TOL_KM, "{name}: range off by {d_range} km");
        }
    }

    /// Rise, culmination and set for one day of ISS passes, with matched UT1.
    #[test]
    fn test_find_events_matches_skyfield() {
        let bridge = PyRustBridge::new().expect("Failed to create Python bridge");
        let ts = Timescale::default();
        let (name, l1, l2) = TLES[2];
        let sat = EarthSatellite::from_tle(l1, l2, Some(name), &ts).unwrap();
        let observer = WGS84.latlon(40.8939, -83.8917, 244.0);
        let t0 = ts.tt_jd(sat.epoch_jd(), None);
        let t1 = ts.tt_jd(sat.epoch_jd() + 1.0, None);

        let py = run_json(
            &bridge,
            &format!(
                r#"
import json
from skyfield.api import load, EarthSatellite, wgs84
ts = load.timescale(delta_t={delta_t})
sat = EarthSatellite("{l1}", "{l2}", None, ts)
observer = wgs84.latlon(40.8939, -83.8917, 244.0)
t, events = sat.find_events(observer, ts.tt_jd({jd0}), ts.tt_jd({jd1}), altitude_degrees=10.0)
rust.collect_string(json.dumps([[ti.tt, int(e)] for ti, e in zip(t, events)]))
"#,
                delta_t = t0.delta_t(),
                jd0 = t0.tt(),
                jd1 = t1.tt(),
            ),
        );
        let py_events: Vec<(f64, i64)> = py
            .as_array()
            .unwrap()
            .iter()
            .map(|e| (e[0].as_f64().unwrap(), e[1].as_i64().unwrap()))
            .collect();

        let rust_events = sat.find_events(&observer, &t0, &t1, &ts, 10.0).unwrap();

        assert!(!py_events.is_empty(), "fixture should contain passes");
        assert_eq!(
            py_events.len(),
            rust_events.len(),
            "event count: Skyfield={py_events:?}"
        );
        for ((py_tt, py_kind), (t, kind)) in py_events.iter().zip(&rust_events) {
            let expected = match py_kind {
                0 => SatelliteEvent::Rise,
                1 => SatelliteEvent::Culminate,
                _ => SatelliteEvent::Set,
            };
            assert_eq!(*kind, expected);
            let diff_s = (t.tt() - py_tt).abs() * DAY_S;
            assert!(diff_s < 1.0, "{kind:?} time off by {diff_s} s");
        }
    }
}
