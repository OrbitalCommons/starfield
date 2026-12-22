//! Kernel-free analytic ephemeris of the Sun, Moon, planets and major moons.
//!
//! [`AnalyticEphemeris`] implements [`Ephemeris`] from closed-form series, so
//! the kernel paths — [`Position::observe`], [`Position::apparent`],
//! [`GeographicPosition::at`] and [`GeographicPosition::altaz`] — run with no
//! JPL SPK file:
//!
//! ```
//! use starfield_core::analyticlib::AnalyticEphemeris;
//! use starfield_core::positions::Ephemeris;
//! use starfield_core::time::Timescale;
//!
//! let mut eph = AnalyticEphemeris::new();
//! let t = Timescale::default().tt_jd(2_460_000.5, None);
//! let earth = eph.body_at("earth", &t).unwrap();
//! let mars = earth.observe("mars", &mut eph, &t).unwrap().apparent(&mut eph, &t).unwrap();
//! let (lon, lat, _) = mars.ecliptic_latlon(&t);
//! # assert!(lon.is_finite() && lat.is_finite());
//! ```
//!
//! # Sources
//!
//! * Sun, Mercury–Neptune and the Earth: VSOP87E (Bretagnon & Francou 1988),
//!   barycentric and referred to the dynamical ecliptic and equinox of J2000,
//!   with the coefficient tables of the `vsop87` crate. The outer planets are
//!   their system barycentres, as in VSOP87 itself.
//! * Moon: the truncated ELP-2000/82 of Meeus, chapter 47 ([`moon`]),
//!   geocentric on the mean ecliptic of date and added to the VSOP87E Earth.
//! * Pluto: the Meeus chapter 37 series ([`pluto`]), heliocentric J2000 and
//!   added to the VSOP87E Sun. Valid 1885–2099 only; other dates are an error.
//! * 19 planetary moons ([`satellites`]): Phobos, Deimos, the Galilean moons,
//!   Mimas–Titan and Iapetus, the five major Uranian moons and Triton, from
//!   theories fitted to the JPL satellite ephemerides, added to Mars or the
//!   system barycentre. Valid 2000–2050 only; other dates are an error.
//!
//! The Moon and Pluto series are ported from `merely-made/turquet` @30833e5,
//! a fork of `saurvs/astro-rust`; the satellite theories from
//! `skyctl-space/skyview` @f1aab341. All are MIT licensed and their notices
//! are kept in those files.
//!
//! VSOP87 ecliptic coordinates are rotated to equatorial with the
//! VSOP87-to-FK5 matrix published with VSOP87, and FK5 is taken as ICRS (the
//! two differ by a few tens of milliarcseconds). The Moon's mean-of-date
//! ecliptic is rotated through the mean obliquity and IAU 2006 precession of
//! date and the ICRS frame bias, i.e. the inverse of the chain [`Time::m_matrix`]
//! applies.
//!
//! VSOP87E velocities are the exact time derivative of the series, summed
//! term by term in the same pass as the position. The Moon and Pluto add a
//! central difference of their (short) Meeus series over
//! ±[`VELOCITY_STEP_DAYS`] to the analytic Earth or Sun velocity.
//!
//! # Accuracy
//!
//! Geocentric apparent ecliptic-of-date positions through
//! [`Position::observe`] and [`Position::apparent`], against Skyfield with
//! DE421 on a 37-day TT grid over 1900–2049 (1,476 epochs per body), worst
//! case in arcsec: Sun 0.03, Mercury 0.05, Venus 0.07, Mars 0.08, Jupiter
//! 0.38, Saturn 0.30, Uranus 1.66, Neptune 2.23, Pluto 1.40, Moon 14.9. The
//! Moon is the weak term, limited by the truncation of the Meeus series.
//!
//! Against DE421 over 1990–2040 the Earth is within 22 km heliocentric and
//! 0.008 m/s in barycentric velocity, but 1,417 km (4.7 light-ms)
//! barycentric: the VSOP87E Sun sits that far from DE421's barycentre. That
//! offset is common to every body and cancels from geocentric directions; it
//! does not cancel from a Rømer delay or BJD, which inherit ~5 ms.
//!
//! With this feature on, prefer this to the two-body Earth–Moon barycentre
//! of [`crate::earthlib::analytic`]: that one is heliocentric and seconds of
//! light-time from the barycentric Earth.
//!
//! # Cost
//!
//! A state is one pass over the VSOP87E terms (a cosine and a sine each); a
//! position is one pass of cosines. Light-time iterations and deflectors need
//! positions only, and the Earth and the deflectors are memoised per TDB
//! instant, so observing several bodies at one instant pays for the observer
//! and deflectors once.
//!
//! [`Position::observe`]: crate::positions::Position::observe
//! [`Position::apparent`]: crate::positions::Position::apparent
//! [`GeographicPosition::at`]: crate::toposlib::GeographicPosition::at
//! [`GeographicPosition::altaz`]: crate::toposlib::GeographicPosition::altaz
//! [`Time::m_matrix`]: crate::time::Time::m_matrix

pub mod moon;
pub mod pluto;
pub mod satellites;
mod vsop87e;

pub use satellites::Satellite;

use nalgebra::Vector3;

use crate::constants::{AU_KM, DAY_S, GM_EARTH, GM_MOON};
use crate::jplephem::errors::{JplephemError, Result};
use crate::positions::Ephemeris;

/// Half-width of the central difference used for velocities, in days.
pub const VELOCITY_STEP_DAYS: f64 = 0.01;

/// Half-width of the central difference for the moons' velocities about
/// their primary, in days. Phobos turns 0.11° in it, so the truncation error
/// is 7e-7 of its speed (1.4 mm/s).
pub const SATELLITE_VELOCITY_STEP_DAYS: f64 = 1e-4;

/// Earth/Moon mass ratio, for the Earth–Moon barycentre.
const EARTH_MOON_MASS_RATIO: f64 = GM_EARTH / GM_MOON;

/// A body the analytic ephemeris can place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnalyticBody {
    /// The solar system barycentre (NAIF 0), the origin.
    SolarSystemBarycenter,
    /// The Sun (NAIF 10).
    Sun,
    /// Mercury (NAIF 1 or 199).
    Mercury,
    /// Venus (NAIF 2 or 299).
    Venus,
    /// The Earth–Moon barycentre (NAIF 3).
    EarthMoonBarycenter,
    /// The Earth (NAIF 399).
    Earth,
    /// The Moon (NAIF 301).
    Moon,
    /// Mars (NAIF 4 or 499).
    Mars,
    /// The Jupiter system barycentre (NAIF 5).
    Jupiter,
    /// The Saturn system barycentre (NAIF 6).
    Saturn,
    /// The Uranus system barycentre (NAIF 7).
    Uranus,
    /// The Neptune system barycentre (NAIF 8).
    Neptune,
    /// Pluto (NAIF 9 or 999), 1885–2099 only.
    Pluto,
    /// A planetary moon (NAIF 401–402, 501–504, 601–606, 608, 701–705,
    /// 801), 2000–2050 only.
    Satellite(Satellite),
}

impl AnalyticBody {
    /// The body for a NAIF ID, or `None` if the ephemeris does not model it.
    ///
    /// The planet centres 599, 699, 799 and 899 are not modelled: VSOP87 gives
    /// the system barycentres, which differ from the planet by up to the
    /// reflex orbit about its satellites. Mars's and Pluto's reflex offsets are
    /// far below the series error, so both IDs map to the same body.
    pub fn from_naif_id(id: i32) -> Option<Self> {
        Some(match id {
            0 => Self::SolarSystemBarycenter,
            10 => Self::Sun,
            1 | 199 => Self::Mercury,
            2 | 299 => Self::Venus,
            3 => Self::EarthMoonBarycenter,
            399 => Self::Earth,
            301 => Self::Moon,
            4 | 499 => Self::Mars,
            5 => Self::Jupiter,
            6 => Self::Saturn,
            7 => Self::Uranus,
            8 => Self::Neptune,
            9 | 999 => Self::Pluto,
            _ => return Satellite::from_naif_id(id).map(Self::Satellite),
        })
    }

    /// The VSOP87E series of this body, if it has one of its own.
    fn series(self) -> Option<&'static vsop87e::Series> {
        Some(match self {
            Self::Sun => &vsop87e::SUN,
            Self::Mercury => &vsop87e::MERCURY,
            Self::Venus => &vsop87e::VENUS,
            Self::Earth => &vsop87e::EARTH,
            Self::Mars => &vsop87e::MARS,
            Self::Jupiter => &vsop87e::JUPITER,
            Self::Saturn => &vsop87e::SATURN,
            Self::Uranus => &vsop87e::URANUS,
            Self::Neptune => &vsop87e::NEPTUNE,
            _ => return None,
        })
    }

    /// Barycentric ICRS position in AU at the TDB Julian date `jd_tdb`.
    pub fn position_au(self, jd_tdb: f64) -> Result<Vector3<f64>> {
        AnalyticEphemeris::new().position(self, jd_tdb)
    }

    /// Barycentric ICRS position (AU) and velocity (AU/day) at `jd_tdb`.
    pub fn state_au(self, jd_tdb: f64) -> Result<(Vector3<f64>, Vector3<f64>)> {
        AnalyticEphemeris::new().state(self, jd_tdb)
    }
}

/// Number of memoised series evaluations [`AnalyticEphemeris`] keeps.
const MEMO_SLOTS: usize = 16;

/// One memoised barycentric evaluation, keyed by body and exact TDB.
#[derive(Debug, Clone, Copy)]
struct Memo {
    body: AnalyticBody,
    tdb_bits: u64,
    position: Vector3<f64>,
    velocity: Option<Vector3<f64>>,
}

/// Kernel-free [`Ephemeris`] for the Sun, Moon, planets, Pluto and 19
/// planetary moons.
///
/// It memoises the Earth and the deflectors (Sun, Jupiter, Saturn) by exact
/// TDB, so the observer, the light-deflecting bodies and the Earth inside the
/// Moon are evaluated once per instant however many targets are observed. A
/// hit returns the stored value, so results are bit-identical to an
/// uncached evaluation. The memo is plain data behind `&mut self`, so the
/// type stays `Send + Sync`; give each thread its own ephemeris.
///
/// See the [module documentation](self) for sources, frames and accuracy.
#[derive(Debug, Clone, Copy, Default)]
pub struct AnalyticEphemeris {
    memo: [Option<Memo>; MEMO_SLOTS],
    next_slot: usize,
}

impl AnalyticEphemeris {
    /// Create the ephemeris with an empty memo.
    pub fn new() -> Self {
        Self::default()
    }

    fn memoised(body: AnalyticBody) -> bool {
        matches!(
            body,
            AnalyticBody::Earth | AnalyticBody::Sun | AnalyticBody::Jupiter | AnalyticBody::Saturn
        )
    }

    fn recall(&self, body: AnalyticBody, tdb: f64) -> Option<&Memo> {
        let bits = tdb.to_bits();
        self.memo
            .iter()
            .flatten()
            .find(|m| m.body == body && m.tdb_bits == bits)
    }

    fn remember(&mut self, memo: Memo) {
        let slot = self
            .memo
            .iter()
            .position(
                |m| matches!(m, Some(m) if m.body == memo.body && m.tdb_bits == memo.tdb_bits),
            )
            .unwrap_or_else(|| {
                let slot = self.next_slot;
                self.next_slot = (slot + 1) % MEMO_SLOTS;
                slot
            });
        self.memo[slot] = Some(memo);
    }

    /// Barycentric ICRS position in AU, through the memo.
    fn position(&mut self, body: AnalyticBody, tdb: f64) -> Result<Vector3<f64>> {
        if let Some(m) = self.recall(body, tdb) {
            return Ok(m.position);
        }
        let position = match body {
            AnalyticBody::Moon => {
                self.position(AnalyticBody::Earth, tdb)? + geocentric_moon_au(tdb)
            }
            AnalyticBody::EarthMoonBarycenter => {
                self.position(AnalyticBody::Earth, tdb)?
                    + geocentric_moon_au(tdb) / (1.0 + EARTH_MOON_MASS_RATIO)
            }
            AnalyticBody::Pluto => {
                let heliocentric = heliocentric_pluto_au(tdb)?;
                self.position(AnalyticBody::Sun, tdb)? + heliocentric
            }
            AnalyticBody::Satellite(satellite) => {
                let from_primary = satellites::from_primary_checked_km(satellite, tdb)?;
                self.position(satellite.primary(), tdb)? + from_primary / AU_KM
            }
            AnalyticBody::SolarSystemBarycenter => Vector3::zeros(),
            _ => match body.series() {
                Some(series) => vsop87_to_icrs(series.position(tdb)),
                None => unreachable!("every other body has a VSOP87E series"),
            },
        };
        if Self::memoised(body) {
            self.remember(Memo {
                body,
                tdb_bits: tdb.to_bits(),
                position,
                velocity: None,
            });
        }
        Ok(position)
    }

    /// Barycentric ICRS position (AU) and velocity (AU/day), through the memo.
    fn state(&mut self, body: AnalyticBody, tdb: f64) -> Result<(Vector3<f64>, Vector3<f64>)> {
        if let Some(Memo {
            position,
            velocity: Some(velocity),
            ..
        }) = self.recall(body, tdb)
        {
            return Ok((*position, *velocity));
        }
        let (position, velocity) = match body {
            AnalyticBody::Moon => {
                let (earth, earth_velocity) = self.state(AnalyticBody::Earth, tdb)?;
                let geocentric = geocentric_moon_au(tdb);
                let rate = central_difference(|t| Ok(geocentric_moon_au(t)), tdb)?;
                (earth + geocentric, earth_velocity + rate)
            }
            AnalyticBody::EarthMoonBarycenter => {
                let (earth, earth_velocity) = self.state(AnalyticBody::Earth, tdb)?;
                let scale = 1.0 + EARTH_MOON_MASS_RATIO;
                let geocentric = geocentric_moon_au(tdb);
                let rate = central_difference(|t| Ok(geocentric_moon_au(t)), tdb)?;
                (earth + geocentric / scale, earth_velocity + rate / scale)
            }
            AnalyticBody::Pluto => {
                let heliocentric = heliocentric_pluto_au(tdb)?;
                let rate = central_difference(heliocentric_pluto_au, tdb)?;
                let (sun, sun_velocity) = self.state(AnalyticBody::Sun, tdb)?;
                (sun + heliocentric, sun_velocity + rate)
            }
            AnalyticBody::Satellite(satellite) => {
                let from_primary = satellites::from_primary_checked_km(satellite, tdb)?;
                // Divide by the step the JD grid actually took: near 2.46e6 a
                // JD is quantised to 40 µs, 2e-6 of this step.
                let (before, after) = (
                    tdb - SATELLITE_VELOCITY_STEP_DAYS,
                    tdb + SATELLITE_VELOCITY_STEP_DAYS,
                );
                let rate = (satellites::from_primary_km(satellite, after)
                    - satellites::from_primary_km(satellite, before))
                    / (after - before);
                let (primary, primary_velocity) = self.state(satellite.primary(), tdb)?;
                (
                    primary + from_primary / AU_KM,
                    primary_velocity + rate / AU_KM,
                )
            }
            AnalyticBody::SolarSystemBarycenter => (Vector3::zeros(), Vector3::zeros()),
            _ => match body.series() {
                Some(series) => {
                    let (position, velocity) = series.state(tdb);
                    (vsop87_to_icrs(position), vsop87_to_icrs(velocity))
                }
                None => unreachable!("every other body has a VSOP87E series"),
            },
        };
        if Self::memoised(body) {
            self.remember(Memo {
                body,
                tdb_bits: tdb.to_bits(),
                position,
                velocity: Some(velocity),
            });
        }
        Ok((position, velocity))
    }
}

impl Ephemeris for AnalyticEphemeris {
    type Body = AnalyticBody;

    fn resolve(&self, name: &str) -> Result<(i32, AnalyticBody)> {
        let id = name
            .parse::<i32>()
            .ok()
            .or_else(|| crate::jplephem::names::target_id(name))
            .ok_or_else(|| JplephemError::Other(format!("Unknown body name: '{name}'")))?;
        let body = AnalyticBody::from_naif_id(id).ok_or_else(|| {
            JplephemError::Other(format!(
                "Body {id} ('{name}') is not in the analytic ephemeris; \
                 the outer planets are available as system barycentres, e.g. 'jupiter barycenter'"
            ))
        })?;
        Ok((id, body))
    }

    fn state_km(
        &mut self,
        body: &AnalyticBody,
        tdb_jd: f64,
    ) -> Result<(Vector3<f64>, Vector3<f64>)> {
        let (position, velocity) = self.state(*body, tdb_jd)?;
        Ok((position * AU_KM, velocity * AU_KM / DAY_S))
    }

    fn position_km(&mut self, body: &AnalyticBody, tdb_jd: f64) -> Result<Vector3<f64>> {
        Ok(self.position(*body, tdb_jd)? * AU_KM)
    }
}

/// Central difference of `f` over ±[`VELOCITY_STEP_DAYS`], per day.
fn central_difference(
    f: impl Fn(f64) -> Result<Vector3<f64>>,
    jd_tdb: f64,
) -> Result<Vector3<f64>> {
    let h = VELOCITY_STEP_DAYS;
    Ok((f(jd_tdb + h)? - f(jd_tdb - h)?) / (2.0 * h))
}

/// The Meeus Pluto relative to the Sun, in ICRS AU; an error outside 1885–2099.
fn heliocentric_pluto_au(jd_tdb: f64) -> Result<Vector3<f64>> {
    if !(pluto::VALID_FROM_JD..=pluto::VALID_TO_JD).contains(&jd_tdb) {
        return Err(JplephemError::OutOfRangeError {
            jd: jd_tdb,
            start_jd: pluto::VALID_FROM_JD,
            end_jd: pluto::VALID_TO_JD,
        });
    }
    let (lon, lat, r) = pluto::heliocentric_ecliptic_j2000(jd_tdb);
    Ok(*crate::framelib::ECLIPJ2000_MATRIX_INV * spherical_to_cartesian(lon, lat, r))
}

/// Rotate VSOP87 J2000 dynamical-ecliptic coordinates to the FK5 equator,
/// with the matrix published alongside VSOP87 (Bretagnon & Francou 1988).
fn vsop87_to_icrs([x, y, z]: [f64; 3]) -> Vector3<f64> {
    Vector3::new(
        x + 0.000_000_440_360 * y - 0.000_000_190_919 * z,
        -0.000_000_479_966 * x + 0.917_482_137_087 * y - 0.397_776_982_902 * z,
        0.397_776_982_902 * y + 0.917_482_137_087 * z,
    )
}

/// The Meeus Moon, rotated from the mean ecliptic of date to ICRS, in AU.
fn geocentric_moon_au(jd_tdb: f64) -> Vector3<f64> {
    let (lon, lat, distance_km) = moon::geocentric_ecliptic_of_date(jd_tdb);
    let ecliptic = spherical_to_cartesian(lon, lat, distance_km / AU_KM);

    let (s, c) = crate::nutationlib::mean_obliquity(jd_tdb).sin_cos();
    let mean_equator = Vector3::new(
        ecliptic.x,
        c * ecliptic.y - s * ecliptic.z,
        s * ecliptic.y + c * ecliptic.z,
    );
    let pb = crate::precessionlib::compute_precession(jd_tdb) * *crate::framelib::ICRS_TO_J2000;
    pb.transpose() * mean_equator
}

fn spherical_to_cartesian(lon: f64, lat: f64, r: f64) -> Vector3<f64> {
    let (sl, cl) = lon.sin_cos();
    let (sb, cb) = lat.sin_cos();
    Vector3::new(r * cb * cl, r * cb * sl, r * sb)
}

#[cfg(test)]
mod tests;
