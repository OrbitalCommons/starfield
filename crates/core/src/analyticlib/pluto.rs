// Ported from merely-made/turquet @30833e5 `src/pluto.rs`, itself a fork of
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

//! Heliocentric Pluto from the periodic series of Meeus, *Astronomical
//! Algorithms* (2nd ed.), chapter 37, fitted to DE200 over 1885–2099.

use crate::constants::{DEG2RAD, J2000};

/// Start of the series' stated validity, 1885 January 1.0 TDB.
pub const VALID_FROM_JD: f64 = 2_409_542.5;
/// End of the series' stated validity, 2100 January 1.0 TDB.
pub const VALID_TO_JD: f64 = 2_488_069.5;

/// One row of Meeus table 37.A: multiples of J, S, P, then the sine and
/// cosine coefficients of longitude (deg), latitude (deg) and radius (AU).
type Term = (i8, i8, i8, f64, f64, f64, f64, f64, f64);

#[rustfmt::skip]
const TERMS: [Term; 43] = [
    (0, 0, 1, -19.799805, 19.850055, -5.452852, -14.974862, 6.6865439, 6.8951812),
    (0, 0, 2, 0.897144, -4.954829, 3.527812, 1.672790, -1.1827535, -0.0332538),
    (0, 0, 3, 0.611149, 1.211027, -1.050748, 0.327647, 0.1593179, -0.1438890),
    (0, 0, 4, -0.341243, -0.189585, 0.178690, -0.292153, -0.0018444, 0.0483220),
    (0, 0, 5, 0.129287, -0.034992, 0.018650, 0.100340, -0.0065977, -0.0085431),
    (0, 0, 6, -0.038164, 0.030893, -0.030697, -0.025823, 0.0031174, -0.0006032),
    (0, 1, -1, 0.020442, -0.009987, 0.004878, 0.011248, -0.0005794, 0.0022161),
    (0, 1, 0, -0.004063, -0.005071, 0.000226, -0.000064, 0.0004601, 0.0004032),
    (0, 1, 1, -0.006016, -0.003336, 0.002030, -0.000836, -0.0001729, 0.0000234),
    (0, 1, 2, -0.003956, 0.003039, 0.000069, -0.000604, -0.0000415, 0.0000702),
    (0, 1, 3, -0.000667, 0.003572, -0.000247, -0.000567, 0.0000239, 0.0000723),
    (0, 2, -2, 0.001276, 0.000501, -0.000057, 0.000001, 0.0000067, -0.0000067),
    (0, 2, -1, 0.001152, -0.000917, -0.000122, 0.000175, 0.0001034, -0.0000451),
    (0, 2, 0, 0.000630, -0.001277, -0.000049, -0.000164, -0.0000129, 0.0000504),
    (1, -1, 0, 0.002571, -0.000459, -0.000197, 0.000199, 0.0000480, -0.0000231),
    (1, -1, 1, 0.000899, -0.001449, -0.000025, 0.000217, 0.0000002, -0.0000441),
    (1, 0, -3, -0.001016, 0.001043, 0.000589, -0.000248, -0.0003359, 0.0000265),
    (1, 0, -2, -0.002343, -0.001012, -0.000269, 0.000711, 0.0007856, -0.0007832),
    (1, 0, -1, 0.007042, 0.000788, 0.000185, 0.000193, 0.0000036, 0.0045763),
    (1, 0, 0, 0.001199, -0.000338, 0.000315, 0.000807, 0.0008663, 0.0008547),
    (1, 0, 1, 0.000418, -0.000067, -0.000130, -0.000043, -0.0000809, -0.0000769),
    (1, 0, 2, 0.000120, -0.000274, 0.000005, 0.000003, 0.0000263, -0.0000144),
    (1, 0, 3, -0.000060, -0.000159, 0.000002, 0.000017, -0.0000126, 0.0000032),
    (1, 0, 4, -0.000082, -0.000029, 0.000002, 0.000005, -0.0000035, -0.0000016),
    (1, 1, -3, -0.000036, -0.000029, 0.000002, 0.000003, -0.0000019, -0.0000004),
    (1, 1, -2, -0.000040, 0.000007, 0.000003, 0.000001, -0.0000015, 0.0000008),
    (1, 1, -1, -0.000014, 0.000022, 0.000002, -0.000001, -0.0000004, 0.0000012),
    (1, 1, 0, 0.000004, 0.000013, 0.000001, -0.000001, 0.0000005, 0.0000006),
    (1, 1, 1, 0.000005, 0.000002, 0.0, -0.000001, 0.0000003, 0.0000001),
    (1, 1, 3, -0.000001, 0.0, 0.0, 0.0, 0.0000006, -0.0000002),
    (2, 0, -6, 0.000002, 0.0, 0.0, -0.000002, 0.0000002, 0.0000002),
    (2, 0, -5, -0.000004, 0.000005, 0.000002, 0.000002, -0.0000002, -0.0000002),
    (2, 0, -4, 0.000004, -0.000007, -0.000007, 0.0, 0.0000014, 0.0000013),
    (2, 0, -3, 0.000014, 0.000024, 0.000010, -0.000008, -0.0000063, 0.0000013),
    (2, 0, -2, -0.000049, -0.000034, -0.000003, 0.000020, 0.0000136, -0.0000236),
    (2, 0, -1, 0.000163, -0.000048, 0.000006, 0.000005, 0.0000273, 0.0001065),
    (2, 0, 0, 0.000009, -0.000024, 0.000014, 0.000017, 0.0000251, 0.0000149),
    (2, 0, 1, -0.000004, 0.000001, -0.000002, 0.0, -0.0000025, -0.0000009),
    (2, 0, 2, -0.000003, 0.000001, 0.0, 0.0, 0.0000009, -0.0000002),
    (2, 0, 3, 0.000001, 0.000003, 0.0, 0.0, -0.0000008, 0.0000007),
    (3, 0, -2, -0.000003, -0.000001, 0.0, 0.000001, 0.0000002, -0.0000010),
    (3, 0, -1, 0.000005, -0.000003, 0.0, 0.0, 0.0000019, 0.0000035),
    (3, 0, 0, 0.0, 0.0, 0.000001, 0.0, 0.0000010, 0.0000003),
];

/// Heliocentric ecliptic longitude and latitude (radians) and radius (AU) of
/// Pluto, referred to the ecliptic and equinox of J2000.0.
///
/// `jd_tdb` is a TDB Julian date. Meeus quotes 0.07 arcsec in longitude,
/// 0.02 arcsec in latitude and 6e-6 AU in radius inside
/// [`VALID_FROM_JD`]..=[`VALID_TO_JD`]; outside it the series is meaningless.
pub fn heliocentric_ecliptic_j2000(jd_tdb: f64) -> (f64, f64, f64) {
    let t = (jd_tdb - J2000) / 36_525.0;
    let j = 34.35 + 3034.9057 * t;
    let s = 50.08 + 1222.1138 * t;
    let p = 238.96 + 144.96 * t;

    let mut longitude = 238.958_116 + 144.96 * t;
    let mut latitude = -3.908_239;
    let mut radius = 40.724_134_6;
    for &(cj, cs, cp, l_sin, l_cos, b_sin, b_cos, r_sin, r_cos) in TERMS.iter() {
        let alpha = (f64::from(cj) * j + f64::from(cs) * s + f64::from(cp) * p) * DEG2RAD;
        let (sin_a, cos_a) = alpha.sin_cos();
        longitude += l_sin * sin_a + l_cos * cos_a;
        latitude += b_sin * sin_a + b_cos * cos_a;
        radius += r_sin * sin_a + r_cos * cos_a;
    }
    (longitude * DEG2RAD, latitude * DEG2RAD, radius)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::RAD2DEG;

    /// Meeus example 37.a: 1992 October 13, 0h TD.
    #[test]
    fn meeus_example_37a() {
        let (lon, lat, r) = heliocentric_ecliptic_j2000(2_448_908.5);
        assert!((lon * RAD2DEG - 232.740_71).abs() < 1e-5);
        assert!((lat * RAD2DEG - 14.587_82).abs() < 1e-5);
        assert!((r - 29.711_111).abs() < 1e-6);
    }
}
