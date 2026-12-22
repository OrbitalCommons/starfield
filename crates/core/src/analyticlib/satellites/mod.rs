// The theory evaluation (`MoonTheory::offset_km`) is ported from
// skyctl-space/skyview @f1aab341 `crates/skyview-core/src/moons.rs`. skyview
// is MIT licensed; its notice follows.
//
// Copyright (c) 2026 The SkyCtl contributors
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

//! Kernel-free positions of 19 planetary moons, valid 2000–2050 only.
//!
//! Phobos and Deimos; Io, Europa, Ganymede and Callisto; Mimas, Enceladus,
//! Tethys, Dione, Rhea, Titan and Iapetus; Miranda, Ariel, Umbriel, Titania
//! and Oberon; and Triton. Each is a compact theory fitted by skyview
//! (`tools/moons/fit.py`, least squares) to the JPL satellite ephemerides
//! served by Horizons (MAR099, JUP365, SAT441, URA111, NEP097): a Kepler
//! ellipse round the pole of the moon's mean orbit plane, a mean longitude
//! with quadratic and cubic terms, an apsis and a node turning at constant
//! rates, and a few periodic terms in km. The table is about 12.7 KB.
//!
//! # Validity
//!
//! The fit window is 2000 January 1.0 to 2050 January 1.0 TDB
//! ([`VALID_FROM_JD`]..=[`VALID_TO_JD`]). Every evaluation outside it is an
//! [`OutOfRangeError`](JplephemError::OutOfRangeError), because the error
//! grows fast outside the window: over 1900–1999 Deimos is 110″ off and
//! Mimas, Tethys and Iapetus over 60″. The window applies to the TDB at which
//! the moon is evaluated, which for [`Position::observe`] is the light-time
//! retarded instant, up to about 4 hours before the observation time.
//!
//! # Accuracy
//!
//! Planet-centred, against Horizons at 62 epochs per moon inside the window,
//! as an angle seen at the planet's closest approach to the Earth: 17 moons
//! are within 0.49″, Iapetus 1.44″ and Mimas 2.43″ (see the tests for the
//! bars). Just past the window, in 2050, Mimas already reaches 4.3″. Horizons
//! is also the theory's training source, so this is out-of-sample but not an
//! independent ephemeris.
//!
//! # Cost
//!
//! [`planetocentric_km`] takes about 0.3 µs per moon. Through
//! [`AnalyticEphemeris`] the VSOP87E primary dominates.
//!
//! # Frames and the planet's centre
//!
//! [`planetocentric_km`] is the geometric position relative to the planet's
//! centre, ICRS axes, in km. Through [`AnalyticEphemeris`] a moon is placed
//! relative to its system barycentre, the body VSOP87E gives, by subtracting
//! the planet's reflex about that barycentre,
//! `Σ GMₖ rₖ / GM_system` over the system's modelled moons (up to about
//! 300 km for Saturn). Mars's reflex is millimetres and is not applied.
//!
//! [`AnalyticEphemeris`]: super::AnalyticEphemeris
//! [`Position::observe`]: crate::positions::Position::observe

mod data;

use nalgebra::Vector3;

use super::AnalyticBody;
use crate::constants::{GM_JUPITER, GM_NEPTUNE, GM_SATURN, GM_URANUS, J2000};
use crate::jplephem::errors::{JplephemError, Result};

/// Start of the fit window, 2000 January 1.0 TDB.
pub const VALID_FROM_JD: f64 = 2_451_544.5;
/// End of the fit window, 2050 January 1.0 TDB.
pub const VALID_TO_JD: f64 = 2_469_807.5;

/// A periodic term: `sin` and `cos` amplitudes (km) of `f * t + p`, for the
/// radial, along-track and normal corrections.
struct Term {
    f: f64,
    p: f64,
    rs: f32,
    rc: f32,
    as_: f32,
    ac: f32,
    ns: f32,
    nc: f32,
}

/// One moon's theory (angles in radians, rates per day, `t` in days since
/// J2000.0 TDB).
struct MoonTheory {
    pole_ra: f64,
    pole_dec: f64,
    a: f64,
    n: f64,
    l0: f64,
    c2: f64,
    c3: f64,
    e: f64,
    w0: f64,
    wd: f64,
    inc: f64,
    om0: f64,
    omd: f64,
    terms: &'static [Term],
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / n, v[1] / n, v[2] / n]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

impl MoonTheory {
    /// Position relative to the planet's centre in km, J2000 equatorial
    /// axes, at `t` days since J2000.0 TDB.
    fn offset_km(&self, t: f64) -> [f64; 3] {
        let l = self.l0 + t * (self.n + t * (self.c2 + t * self.c3));
        let w = self.w0 + self.wd * t;
        let om = self.om0 + self.omd * t;
        let m = (l - w).rem_euclid(std::f64::consts::TAU);
        let mut ea = m + self.e * m.sin();
        for _ in 0..8 {
            let d = (ea - self.e * ea.sin() - m) / (1.0 - self.e * ea.cos());
            ea -= d;
            if d.abs() < 1e-14 {
                break;
            }
        }
        let (xp, yp) = (
            self.a * (ea.cos() - self.e),
            self.a * (1.0 - self.e * self.e).sqrt() * ea.sin(),
        );
        let (so, co) = om.sin_cos();
        let (sw, cw) = (w - om).sin_cos();
        let (si, ci) = self.inc.sin_cos();
        let x = xp * (co * cw - so * sw * ci) - yp * (co * sw + so * cw * ci);
        let y = xp * (so * cw + co * sw * ci) - yp * (so * sw - co * cw * ci);
        let z = xp * sw * si + yp * cw * si;
        let (sd, cd) = self.pole_dec.sin_cos();
        let pole = [cd * self.pole_ra.cos(), cd * self.pole_ra.sin(), sd];
        let x0 = unit(cross([0.0, 0.0, 1.0], pole));
        let y0 = cross(pole, x0);
        let mut r = [0.0; 3];
        for k in 0..3 {
            r[k] = x * x0[k] + y * y0[k] + z * pole[k];
        }
        if !self.terms.is_empty() {
            let (mut dr, mut da, mut dn) = (0.0, 0.0, 0.0);
            for q in self.terms {
                let (s, c) = (q.f * t + q.p).sin_cos();
                dr += s * q.rs as f64 + c * q.rc as f64;
                da += s * q.as_ as f64 + c * q.ac as f64;
                dn += s * q.ns as f64 + c * q.nc as f64;
            }
            let rh = unit(r);
            let ah = unit(cross(pole, rh));
            for k in 0..3 {
                r[k] += dr * rh[k] + da * ah[k] + dn * pole[k];
            }
        }
        r
    }
}

/// A planetary moon the analytic ephemeris can place, 2000–2050 only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Satellite {
    /// Phobos (NAIF 401).
    Phobos,
    /// Deimos (NAIF 402).
    Deimos,
    /// Io (NAIF 501).
    Io,
    /// Europa (NAIF 502).
    Europa,
    /// Ganymede (NAIF 503).
    Ganymede,
    /// Callisto (NAIF 504).
    Callisto,
    /// Mimas (NAIF 601).
    Mimas,
    /// Enceladus (NAIF 602).
    Enceladus,
    /// Tethys (NAIF 603).
    Tethys,
    /// Dione (NAIF 604).
    Dione,
    /// Rhea (NAIF 605).
    Rhea,
    /// Titan (NAIF 606).
    Titan,
    /// Iapetus (NAIF 608).
    Iapetus,
    /// Ariel (NAIF 701).
    Ariel,
    /// Umbriel (NAIF 702).
    Umbriel,
    /// Titania (NAIF 703).
    Titania,
    /// Oberon (NAIF 704).
    Oberon,
    /// Miranda (NAIF 705).
    Miranda,
    /// Triton (NAIF 801).
    Triton,
}

/// One catalogue row: the moon, its NAIF ID, its GM in km³/s² (Horizons
/// physical data, for the planet's reflex; zero for Mars's moons, whose
/// reflex is not applied) and its theory.
struct Moon {
    satellite: Satellite,
    naif_id: i32,
    gm: f64,
    theory: &'static MoonTheory,
}

/// Every moon, grouped by planet and in [`Satellite`] order.
const MOONS: [Moon; 19] = [
    moon(Satellite::Phobos, 401, 0.0, &data::PHOBOS),
    moon(Satellite::Deimos, 402, 0.0, &data::DEIMOS),
    moon(Satellite::Io, 501, 5_959.915_5, &data::IO),
    moon(Satellite::Europa, 502, 3_202.712_1, &data::EUROPA),
    moon(Satellite::Ganymede, 503, 9_887.832_8, &data::GANYMEDE),
    moon(Satellite::Callisto, 504, 7_179.283_4, &data::CALLISTO),
    moon(Satellite::Mimas, 601, 2.503_489, &data::MIMAS),
    moon(Satellite::Enceladus, 602, 7.210_367, &data::ENCELADUS),
    moon(Satellite::Tethys, 603, 41.21, &data::TETHYS),
    moon(Satellite::Dione, 604, 73.116, &data::DIONE),
    moon(Satellite::Rhea, 605, 153.94, &data::RHEA),
    moon(Satellite::Titan, 606, 8_978.14, &data::TITAN),
    moon(Satellite::Iapetus, 608, 120.52, &data::IAPETUS),
    moon(Satellite::Ariel, 701, 83.43, &data::ARIEL),
    moon(Satellite::Umbriel, 702, 85.40, &data::UMBRIEL),
    moon(Satellite::Titania, 703, 222.8, &data::TITANIA),
    moon(Satellite::Oberon, 704, 205.34, &data::OBERON),
    moon(Satellite::Miranda, 705, 4.3, &data::MIRANDA),
    moon(Satellite::Triton, 801, 1_428.495, &data::TRITON),
];

const fn moon(satellite: Satellite, naif_id: i32, gm: f64, theory: &'static MoonTheory) -> Moon {
    Moon {
        satellite,
        naif_id,
        gm,
        theory,
    }
}

impl Satellite {
    /// Every modelled moon, grouped by planet.
    pub const ALL: [Satellite; 19] = [
        Self::Phobos,
        Self::Deimos,
        Self::Io,
        Self::Europa,
        Self::Ganymede,
        Self::Callisto,
        Self::Mimas,
        Self::Enceladus,
        Self::Tethys,
        Self::Dione,
        Self::Rhea,
        Self::Titan,
        Self::Iapetus,
        Self::Ariel,
        Self::Umbriel,
        Self::Titania,
        Self::Oberon,
        Self::Miranda,
        Self::Triton,
    ];

    fn row(self) -> &'static Moon {
        &MOONS[self as usize]
    }

    /// The moon for a NAIF ID, or `None` if it is not modelled.
    pub fn from_naif_id(id: i32) -> Option<Self> {
        MOONS.iter().find(|m| m.naif_id == id).map(|m| m.satellite)
    }

    /// The moon's NAIF ID, e.g. 501 for Io.
    pub fn naif_id(self) -> i32 {
        self.row().naif_id
    }

    /// The moon's NAIF name in lower case, e.g. `"io"`, which
    /// [`Position::observe`](crate::positions::Position::observe) resolves.
    pub fn name(self) -> &'static str {
        match self {
            Self::Phobos => "phobos",
            Self::Deimos => "deimos",
            Self::Io => "io",
            Self::Europa => "europa",
            Self::Ganymede => "ganymede",
            Self::Callisto => "callisto",
            Self::Mimas => "mimas",
            Self::Enceladus => "enceladus",
            Self::Tethys => "tethys",
            Self::Dione => "dione",
            Self::Rhea => "rhea",
            Self::Titan => "titan",
            Self::Iapetus => "iapetus",
            Self::Ariel => "ariel",
            Self::Umbriel => "umbriel",
            Self::Titania => "titania",
            Self::Oberon => "oberon",
            Self::Miranda => "miranda",
            Self::Triton => "triton",
        }
    }

    /// The body the moon orbits as the analytic ephemeris models it: Mars,
    /// or the Jupiter, Saturn, Uranus or Neptune system barycentre.
    pub fn primary(self) -> AnalyticBody {
        match self.naif_id() / 100 {
            4 => AnalyticBody::Mars,
            5 => AnalyticBody::Jupiter,
            6 => AnalyticBody::Saturn,
            7 => AnalyticBody::Uranus,
            _ => AnalyticBody::Neptune,
        }
    }

    /// GM of the primary's whole system, or `None` for Mars, whose reflex
    /// is not applied.
    fn system_gm(self) -> Option<f64> {
        match self.naif_id() / 100 {
            5 => Some(GM_JUPITER),
            6 => Some(GM_SATURN),
            7 => Some(GM_URANUS),
            8 => Some(GM_NEPTUNE),
            _ => None,
        }
    }
}

/// The out-of-window error, or `Ok` inside 2000–2050 TDB.
fn check_window(jd_tdb: f64) -> Result<()> {
    if (VALID_FROM_JD..=VALID_TO_JD).contains(&jd_tdb) {
        Ok(())
    } else {
        Err(JplephemError::OutOfRangeError {
            jd: jd_tdb,
            start_jd: VALID_FROM_JD,
            end_jd: VALID_TO_JD,
        })
    }
}

/// Geometric position of `satellite` relative to its planet's centre, ICRS
/// axes, in km, at the TDB Julian date `jd_tdb`; an error outside 2000–2050.
pub fn planetocentric_km(satellite: Satellite, jd_tdb: f64) -> Result<Vector3<f64>> {
    check_window(jd_tdb)?;
    Ok(Vector3::from(
        satellite.row().theory.offset_km(jd_tdb - J2000),
    ))
}

/// Position relative to the primary as the ephemeris models it (the system
/// barycentre), in km, without the window check.
pub(super) fn from_primary_km(satellite: Satellite, jd_tdb: f64) -> Vector3<f64> {
    let t = jd_tdb - J2000;
    let own = Vector3::from(satellite.row().theory.offset_km(t));
    let Some(system_gm) = satellite.system_gm() else {
        return own;
    };
    let primary = satellite.primary();
    let reflex: Vector3<f64> = MOONS
        .iter()
        .filter(|m| m.satellite.primary() == primary)
        .map(|m| {
            let r = if m.satellite == satellite {
                own
            } else {
                Vector3::from(m.theory.offset_km(t))
            };
            r * (m.gm / system_gm)
        })
        .sum();
    own - reflex
}

/// [`from_primary_km`] behind the window check.
pub(super) fn from_primary_checked_km(satellite: Satellite, jd_tdb: f64) -> Result<Vector3<f64>> {
    check_window(jd_tdb)?;
    Ok(from_primary_km(satellite, jd_tdb))
}

#[cfg(test)]
mod tests;
