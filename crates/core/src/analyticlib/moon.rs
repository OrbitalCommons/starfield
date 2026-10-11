// Ported from merely-made/turquet @30833e5 `src/lunar.rs`, itself a fork of
// saurvs/astro-rust. Both are MIT licensed; their notice follows.
//
// Copyright (c) 2015, 2016 Saurav Sachidanand
// Copyright 2026 Turquet contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

//! Geocentric Moon from the truncated ELP-2000/82 series of Meeus,
//! *Astronomical Algorithms* (2nd ed.), chapter 47.
//!
//! The series is referred to the mean ecliptic and equinox of date. Meeus
//! folds the constant part of the light-time effect (-0.70 arcsec) into the
//! mean longitude; it is removed here, because [`Position::observe`] applies
//! light-time itself.
//!
//! [`Position::observe`]: crate::positions::Position::observe

use crate::constants::{DEG2RAD, J2000};

/// Meeus's light-time constant in the mean longitude, in degrees.
const LIGHT_TIME_IN_MEAN_LONGITUDE_DEG: f64 = -0.70 / 3600.0;

/// Mean distance term of the radius series, in km.
const MEAN_DISTANCE_KM: f64 = 385_000.56;

/// Meeus table 47.A: multiples of D, M, M', F, then sine coefficients of
/// longitude (1e-6 deg) and cosine coefficients of distance (1e-3 km).
#[rustfmt::skip]
const LONGITUDE_DISTANCE: [(i8, i8, i8, i8, i32, i32); 60] = [
    (0, 0, 1, 0, 6288774, -20905355),
    (2, 0, -1, 0, 1274027, -3699111),
    (2, 0, 0, 0, 658314, -2955968),
    (0, 0, 2, 0, 213618, -569925),
    (0, 1, 0, 0, -185116, 48888),
    (0, 0, 0, 2, -114332, -3149),
    (2, 0, -2, 0, 58793, 246158),
    (2, -1, -1, 0, 57066, -152138),
    (2, 0, 1, 0, 53322, -170733),
    (2, -1, 0, 0, 45758, -204586),
    (0, 1, -1, 0, -40923, -129620),
    (1, 0, 0, 0, -34720, 108743),
    (0, 1, 1, 0, -30383, 104755),
    (2, 0, 0, -2, 15327, 10321),
    (0, 0, 1, 2, -12528, 0),
    (0, 0, 1, -2, 10980, 79661),
    (4, 0, -1, 0, 10675, -34782),
    (0, 0, 3, 0, 10034, -23210),
    (4, 0, -2, 0, 8548, -21636),
    (2, 1, -1, 0, -7888, 24208),
    (2, 1, 0, 0, -6766, 30824),
    (1, 0, -1, 0, -5163, -8379),
    (1, 1, 0, 0, 4987, -16675),
    (2, -1, 1, 0, 4036, -12831),
    (2, 0, 2, 0, 3994, -10445),
    (4, 0, 0, 0, 3861, -11650),
    (2, 0, -3, 0, 3665, 14403),
    (0, 1, -2, 0, -2689, -7003),
    (2, 0, -1, 2, -2602, 0),
    (2, -1, -2, 0, 2390, 10056),
    (1, 0, 1, 0, -2348, 6322),
    (2, -2, 0, 0, 2236, -9884),
    (0, 1, 2, 0, -2120, 5751),
    (0, 2, 0, 0, -2069, 0),
    (2, -2, -1, 0, 2048, -4950),
    (2, 0, 1, -2, -1773, 4130),
    (2, 0, 0, 2, -1595, 0),
    (4, -1, -1, 0, 1215, -3958),
    (0, 0, 2, 2, -1110, 0),
    (3, 0, -1, 0, -892, 3258),
    (2, 1, 1, 0, -810, 2616),
    (4, -1, -2, 0, 759, -1897),
    (0, 2, -1, 0, -713, -2117),
    (2, 2, -1, 0, -700, 2354),
    (2, 1, -2, 0, 691, 0),
    (2, -1, 0, -2, 596, 0),
    (4, 0, 1, 0, 549, -1423),
    (0, 0, 4, 0, 537, -1117),
    (4, -1, 0, 0, 520, -1571),
    (1, 0, -2, 0, -487, -1739),
    (2, 1, 0, -2, -399, 0),
    (0, 0, 2, -2, -381, -4421),
    (1, 1, 1, 0, 351, 0),
    (3, 0, -2, 0, -340, 0),
    (4, 0, -3, 0, 330, 0),
    (2, -1, 2, 0, 327, 0),
    (0, 2, 1, 0, -323, 1165),
    (1, 1, -1, 0, 299, 0),
    (2, 0, 3, 0, 294, 0),
    (2, 0, -1, -2, 0, 8752),
];

/// Meeus table 47.B: multiples of D, M, M', F, then sine coefficients of
/// latitude (1e-6 deg).
#[rustfmt::skip]
const LATITUDE: [(i8, i8, i8, i8, i32); 60] = [
    (0, 0, 0, 1, 5128122),
    (0, 0, 1, 1, 280602),
    (0, 0, 1, -1, 277693),
    (2, 0, 0, -1, 173237),
    (2, 0, -1, 1, 55413),
    (2, 0, -1, -1, 46271),
    (2, 0, 0, 1, 32573),
    (0, 0, 2, 1, 17198),
    (2, 0, 1, -1, 9266),
    (0, 0, 2, -1, 8822),
    (2, -1, 0, -1, 8216),
    (2, 0, -2, -1, 4324),
    (2, 0, 1, 1, 4200),
    (2, 1, 0, -1, -3359),
    (2, -1, -1, 1, 2463),
    (2, -1, 0, 1, 2211),
    (2, -1, -1, -1, 2065),
    (0, 1, -1, -1, -1870),
    (4, 0, -1, -1, 1828),
    (0, 1, 0, 1, -1794),
    (0, 0, 0, 3, -1749),
    (0, 1, -1, 1, -1565),
    (1, 0, 0, 1, -1491),
    (0, 1, 1, 1, -1475),
    (0, 1, 1, -1, -1410),
    (0, 1, 0, -1, -1344),
    (1, 0, 0, -1, -1335),
    (0, 0, 3, 1, 1107),
    (4, 0, 0, -1, 1021),
    (4, 0, -1, 1, 833),
    (0, 0, 1, -3, 777),
    (4, 0, -2, 1, 671),
    (2, 0, 0, -3, 607),
    (2, 0, 2, -1, 596),
    (2, -1, 1, -1, 491),
    (2, 0, -2, 1, -451),
    (0, 0, 3, -1, 439),
    (2, 0, 2, 1, 422),
    (2, 0, -3, -1, 421),
    (2, 1, -1, 1, -366),
    (2, 1, 0, 1, -351),
    (4, 0, 0, 1, 331),
    (2, -1, 1, 1, 315),
    (2, -2, 0, -1, 302),
    (0, 0, 1, 3, -283),
    (2, 1, 1, -1, -229),
    (1, 1, 0, -1, 223),
    (1, 1, 0, 1, 223),
    (0, 1, -2, -1, -220),
    (2, 1, -1, -1, -220),
    (1, 0, 1, 1, -185),
    (2, -1, -2, -1, 181),
    (0, 1, 2, 1, -177),
    (4, 0, -2, -1, 176),
    (4, -1, -1, -1, 166),
    (1, 0, 1, -1, -164),
    (4, 0, 1, -1, 132),
    (1, 0, -1, -1, -119),
    (4, -1, 0, -1, 115),
    (2, -2, 0, 1, 107),
];

/// Evaluate `c[0] + c[1] t + c[2] t^2 + ...` and reduce to radians in [0, 2pi).
fn angle_polynomial(t: f64, c: &[f64]) -> f64 {
    let degrees = c.iter().rev().fold(0.0, |acc, &k| acc * t + k);
    degrees.rem_euclid(360.0) * DEG2RAD
}

/// Geometric geocentric ecliptic longitude and latitude (radians) and
/// distance (km) of the Moon, on the mean ecliptic and equinox of date.
///
/// `jd_tdb` is a TDB (equivalently TT, for this series) Julian date. Meeus
/// quotes the truncated series at 10 arcsec in longitude and 4 arcsec in
/// latitude.
pub fn geocentric_ecliptic_of_date(jd_tdb: f64) -> (f64, f64, f64) {
    let t = (jd_tdb - J2000) / 36_525.0;

    let mean_longitude = angle_polynomial(
        t,
        &[
            218.316_447_7 - LIGHT_TIME_IN_MEAN_LONGITUDE_DEG,
            481_267.881_234_21,
            -0.001_578_6,
            1.0 / 538_841.0,
            -1.0 / 65_194_000.0,
        ],
    );
    let elongation = angle_polynomial(
        t,
        &[
            297.850_192_1,
            445_267.111_403_4,
            -0.001_881_9,
            1.0 / 545_868.0,
            -1.0 / 113_065_000.0,
        ],
    );
    let sun_anomaly = angle_polynomial(
        t,
        &[
            357.529_109_2,
            35_999.050_290_9,
            -0.000_153_6,
            1.0 / 24_490_000.0,
        ],
    );
    let moon_anomaly = angle_polynomial(
        t,
        &[
            134.963_396_4,
            477_198.867_505_5,
            0.008_741_4,
            1.0 / 69_699.0,
            -1.0 / 14_712_000.0,
        ],
    );
    let latitude_argument = angle_polynomial(
        t,
        &[
            93.272_095_0,
            483_202.017_523_3,
            -0.003_653_9,
            -1.0 / 3_526_000.0,
            1.0 / 863_310_000.0,
        ],
    );
    let a1 = angle_polynomial(t, &[119.75, 131.849]);
    let a2 = angle_polynomial(t, &[53.09, 479_264.29]);
    let a3 = angle_polynomial(t, &[313.45, 481_266.484]);

    // Eccentricity of Earth's orbit, scaling the terms that contain M.
    let e = 1.0 - t * (0.002_516 + t * 0.000_007_4);
    let e_factor = |m: i8| match m.abs() {
        1 => e,
        2 => e * e,
        _ => 1.0,
    };
    let argument = |d: i8, m: i8, mp: i8, f: i8| {
        f64::from(d) * elongation
            + f64::from(m) * sun_anomaly
            + f64::from(mp) * moon_anomaly
            + f64::from(f) * latitude_argument
    };

    let (mut sum_l, mut sum_r) = (0.0, 0.0);
    for &(d, m, mp, f, l, r) in LONGITUDE_DISTANCE.iter() {
        let arg = argument(d, m, mp, f);
        let scale = e_factor(m);
        sum_l += f64::from(l) * scale * arg.sin();
        sum_r += f64::from(r) * scale * arg.cos();
    }

    let mut sum_b = 0.0;
    for &(d, m, mp, f, b) in LATITUDE.iter() {
        sum_b += f64::from(b) * e_factor(m) * argument(d, m, mp, f).sin();
    }

    // Additive terms: Venus (A1), Jupiter (A2), and the Earth's flattening.
    sum_l +=
        3958.0 * a1.sin() + 1962.0 * (mean_longitude - latitude_argument).sin() + 318.0 * a2.sin();
    sum_b += -2235.0 * mean_longitude.sin()
        + 382.0 * a3.sin()
        + 175.0 * ((a1 - latitude_argument).sin() + (a1 + latitude_argument).sin())
        + 127.0 * (mean_longitude - moon_anomaly).sin()
        - 115.0 * (mean_longitude + moon_anomaly).sin();

    let longitude = mean_longitude + sum_l * 1e-6 * DEG2RAD;
    let latitude = sum_b * 1e-6 * DEG2RAD;
    let distance_km = MEAN_DISTANCE_KM + sum_r * 1e-3;
    (longitude, latitude, distance_km)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::RAD2DEG;

    /// Meeus example 47.a: 1992 April 12, 0h TD.
    #[test]
    fn meeus_example_47a() {
        let (lon, lat, dist) = geocentric_ecliptic_of_date(2_448_724.5);
        // Meeus prints lambda = 133.162655 (with light-time) and beta = -3.229126.
        let light_time_free = 133.162_655 - LIGHT_TIME_IN_MEAN_LONGITUDE_DEG;
        assert!((lon * RAD2DEG - light_time_free).abs() < 2e-6);
        assert!((lat * RAD2DEG - -3.229_126).abs() < 2e-6);
        assert!((dist - 368_409.7).abs() < 0.1);
    }
}
