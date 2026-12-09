//! Gaia DR4 non-single-star photocentre motion.
//!
//! Implements the barycentric tangent-plane terms in ESA DR4 §11.2.4,
//! equations 11.5, 11.8, 11.12, 11.14, 11.19 and 11.22. Time is Julian
//! years in TCB, offsets are [east = alpha*, north] in mas. This is not
//! an apparent-place calculation: parallax, aberration and observer light-time
//! are separate. Polynomial models should not be extrapolated arbitrarily.

use super::Equatorial;
use serde::{Deserialize, Serialize};

/// Invalid model parameters or missing observation data.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum MotionError {
    #[error("non-finite or out-of-range astrometric model parameter: {0}")]
    Invalid(&'static str),
    #[error(
        "this variability-induced motion model requires positive finite G-band flux/reference flux"
    )]
    MissingFlux,
    #[error("Kepler equation did not converge")]
    NoConvergence,
}

/// A projected photocentre orbit. A,B,F,G are Thiele–Innes constants in mas:
/// north=A X+F Y, east=B X+G Y. Periastron is days relative to the
/// astrometric reference epoch; period is days, eccentricity is dimensionless.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PhotocentreOrbit {
    pub a: f64,
    pub b: f64,
    pub f: f64,
    pub g: f64,
    pub period_days: f64,
    pub eccentricity: f64,
    pub periastron_days: f64,
}

impl PhotocentreOrbit {
    /// Convert Campbell elements (angles in radians, semimajor axis in mas).
    pub fn from_campbell(
        axis: f64,
        omega: f64,
        node: f64,
        inclination: f64,
        period_days: f64,
        eccentricity: f64,
        periastron_days: f64,
    ) -> Result<Self, MotionError> {
        finite(&[axis, omega, node, inclination])?;
        if axis < 0.0 {
            return Err(MotionError::Invalid("semimajor axis"));
        }
        let (so, co) = omega.sin_cos();
        let (sn, cn) = node.sin_cos();
        let ci = inclination.cos();
        let orbit = Self {
            a: axis * (co * cn - so * sn * ci),
            b: axis * (co * sn + so * cn * ci),
            f: axis * (-so * cn - co * sn * ci),
            g: axis * (-so * sn + co * cn * ci),
            period_days,
            eccentricity,
            periastron_days,
        };
        orbit.validate()?;
        Ok(orbit)
    }
    /// Check finite coefficients, a positive period and elliptical eccentricity.
    pub fn validate(&self) -> Result<(), MotionError> {
        finite(&[
            self.a,
            self.b,
            self.f,
            self.g,
            self.period_days,
            self.eccentricity,
            self.periastron_days,
        ])?;
        if self.period_days <= 0.0 || !(0.0..1.0).contains(&self.eccentricity) {
            return Err(MotionError::Invalid("period/eccentricity"));
        }
        Ok(())
    }
    /// Evaluate the east/north orbital displacement at elapsed Julian years.
    pub fn offset_mas(&self, years: f64) -> Result<[f64; 2], MotionError> {
        self.validate()?;
        finite(&[years])?;
        let mean = ((years * 365.25 - self.periastron_days) / self.period_days).rem_euclid(1.0)
            * std::f64::consts::TAU;
        if !mean.is_finite() {
            return Err(MotionError::Invalid("orbital phase"));
        }
        // Bracketed Newton iteration is robust even for e close to one.
        let (mut lo, mut hi) = (0.0, std::f64::consts::TAU);
        let mut e_anomaly = mean;
        for _ in 0..100 {
            let residual = e_anomaly - self.eccentricity * e_anomaly.sin() - mean;
            if residual.abs() < 1e-14 {
                let x = e_anomaly.cos() - self.eccentricity;
                let y = (1.0 - self.eccentricity * self.eccentricity).sqrt() * e_anomaly.sin();
                return Ok([self.b * x + self.g * y, self.a * x + self.f * y]);
            }
            if residual > 0.0 {
                hi = e_anomaly;
            } else {
                lo = e_anomaly;
            }
            let step = e_anomaly - residual / (1.0 - self.eccentricity * e_anomaly.cos());
            e_anomaly = if step > lo && step < hi {
                step
            } else {
                (lo + hi) * 0.5
            };
        }
        Err(MotionError::NoConvergence)
    }
}

/// Nonlinear additions to the tabulated position and proper motion.
/// All two-component arrays are [east, north]; no cos(dec) division here.
/// VIM flux input is F(t)/reference_flux, NOT instrumental image counts.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum NonlinearMotion {
    /// DR4 centered acceleration/jerk: a*(dt²-1.5²)/2 + j*dt*(dt²-2²)/6.
    Acceleration {
        acceleration: [f64; 2],
        jerk: [f64; 2],
    },
    /// Sum of independent photocentre orbits, optionally with centered trends.
    Orbits {
        orbits: Vec<PhotocentreOrbit>,
        acceleration: [f64; 2],
        jerk: [f64; 2],
    },
    /// VIMF/VIML, (reference_flux/F(t)-1)*(offset + derivative*dt).
    Vim {
        offset: [f64; 2],
        derivative: [f64; 2],
    },
    /// VIMA2/VIMA4, ESA equation 11.19.
    VimAcceleration {
        offset: [f64; 2],
        proper_motion: [f64; 2],
        acceleration_rho: f64,
        jerk: [f64; 2],
        flux_factor_cms: f64,
    },
    /// VIMO: (1-flux_factor_cms*reference_flux/F(t))*variable-component orbit.
    VimOrbit {
        orbit: PhotocentreOrbit,
        flux_factor_cms: f64,
    },
}

fn finite(values: &[f64]) -> Result<(), MotionError> {
    if values.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        Err(MotionError::Invalid("non-finite coefficient/time"))
    }
}
fn inverse_flux(ratio: Option<f64>) -> Result<f64, MotionError> {
    ratio
        .filter(|r| r.is_finite() && *r > 0.0)
        .map(|r| 1.0 / r)
        .filter(|v| v.is_finite())
        .ok_or(MotionError::MissingFlux)
}
fn trend(dt: f64, acceleration: [f64; 2], jerk: [f64; 2]) -> Result<[f64; 2], MotionError> {
    finite(&acceleration)?;
    finite(&jerk)?;
    Ok(std::array::from_fn(|i| {
        acceleration[i] * (dt * dt - 2.25) / 2.0 + jerk[i] * dt * (dt * dt - 4.0) / 6.0
    }))
}
impl NonlinearMotion {
    /// Evaluate the nonlinear correction; VIM models require a flux ratio.
    pub fn offset_mas(&self, dt: f64, flux_ratio: Option<f64>) -> Result<[f64; 2], MotionError> {
        finite(&[dt])?;
        let offset = match self {
            Self::Acceleration { acceleration, jerk } => trend(dt, *acceleration, *jerk)?,
            Self::Orbits {
                orbits,
                acceleration,
                jerk,
            } => {
                if orbits.is_empty() {
                    return Err(MotionError::Invalid("empty orbit list"));
                }
                let mut sum = trend(dt, *acceleration, *jerk)?;
                for orbit in orbits {
                    let d = orbit.offset_mas(dt)?;
                    for i in 0..2 {
                        sum[i] += d[i];
                    }
                }
                sum
            }
            Self::Vim { offset, derivative } => {
                finite(offset)?;
                finite(derivative)?;
                let f = inverse_flux(flux_ratio)? - 1.0;
                std::array::from_fn(|i| f * (offset[i] + derivative[i] * dt))
            }
            Self::VimAcceleration {
                offset,
                proper_motion,
                acceleration_rho,
                jerk,
                flux_factor_cms,
            } => {
                finite(offset)?;
                finite(proper_motion)?;
                finite(jerk)?;
                finite(&[*acceleration_rho, *flux_factor_cms])?;
                if *flux_factor_cms <= 0.0 {
                    return Err(MotionError::Invalid("flux factor"));
                }
                let f = inverse_flux(flux_ratio)?;
                std::array::from_fn(|i| {
                    (1.0 - flux_factor_cms)
                        * (acceleration_rho * offset[i] * (dt * dt - 2.25) / 2.0
                            + jerk[i] * dt * (dt * dt - 4.0) / 6.0)
                        + flux_factor_cms
                            * (1.0 - f)
                            * ((1.0 + acceleration_rho * dt * dt / 2.0) * offset[i]
                                + proper_motion[i] * dt
                                + jerk[i] * dt.powi(3) / 6.0)
                })
            }
            Self::VimOrbit {
                orbit,
                flux_factor_cms,
            } => {
                finite(&[*flux_factor_cms])?;
                if *flux_factor_cms <= 0.0 {
                    return Err(MotionError::Invalid("flux factor"));
                }
                let f = 1.0 - flux_factor_cms * inverse_flux(flux_ratio)?;
                orbit.offset_mas(dt)?.map(|x| x * f)
            }
        };
        finite(&offset)?;
        Ok(offset)
    }
}

/// Tabulated barycentric astrometry plus its complete nonlinear correction.
/// Coordinates are radians, proper motion mas/year, epoch Julian TCB years.
/// The correction at dt=0 is deliberately NOT subtracted: Gaia's tabulated
/// barycentre/mean position is not generally the instantaneous photocentre.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NonlinearAstrometry {
    pub ra_rad: f64,
    pub dec_rad: f64,
    pub ref_epoch: f64,
    pub proper_motion: [f64; 2],
    pub motion: NonlinearMotion,
}
impl NonlinearAstrometry {
    /// Evaluate barycentric photocentre coordinates at a Julian TCB epoch.
    pub fn position_at(
        &self,
        epoch: f64,
        flux_ratio: Option<f64>,
    ) -> Result<Equatorial, MotionError> {
        finite(&[self.ra_rad, self.dec_rad, self.ref_epoch, epoch])?;
        finite(&self.proper_motion)?;
        if self.dec_rad.abs() > std::f64::consts::FRAC_PI_2 {
            return Err(MotionError::Invalid("declination"));
        }
        let dt = epoch - self.ref_epoch;
        let d = self.motion.offset_mas(dt, flux_ratio)?;
        let scale = std::f64::consts::PI / (180.0 * 3600.0 * 1000.0);
        let east = (d[0] + self.proper_motion[0] * dt) * scale;
        let north = (d[1] + self.proper_motion[1] * dt) * scale;
        finite(&[east, north])?;
        // Tangent-plane embedding avoids the pole singularity of dRA/cos(dec).
        let (sr, cr) = self.ra_rad.sin_cos();
        let (sd, cd) = self.dec_rad.sin_cos();
        let x = cd * cr - east * sr - north * sd * cr;
        let y = cd * sr + east * cr - north * sd * sr;
        let z = sd + north * cd;
        Ok(Equatorial::new(
            y.atan2(x).rem_euclid(std::f64::consts::TAU),
            z.atan2(x.hypot(y)),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn close(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-10, "{a} != {b}");
    }
    #[test]
    fn centered_dr4_acceleration_and_jerk() {
        let a = NonlinearMotion::Acceleration {
            acceleration: [2.0, 0.0],
            jerk: [0.0, 6.0],
        };
        assert_eq!(a.offset_mas(0.0, None).unwrap(), [-2.25, 0.0]);
        close(a.offset_mas(1.5, None).unwrap()[0], 0.0);
        close(a.offset_mas(-1.5, None).unwrap()[0], 0.0);
        close(a.offset_mas(2.0, None).unwrap()[1], 0.0);
        close(a.offset_mas(-2.0, None).unwrap()[1], 0.0);
        close(a.offset_mas(1.0, None).unwrap()[1], -3.0);
    }
    #[test]
    fn orbit_orientation_phase_and_high_eccentricity() {
        let mut o = PhotocentreOrbit::from_campbell(10.0, 0.0, 0.0, 0.0, 365.25, 0.0, 0.0).unwrap();
        let d = o.offset_mas(0.0).unwrap();
        close(d[0], 0.0);
        close(d[1], 10.0);
        let d = o.offset_mas(0.25).unwrap();
        close(d[0], 10.0);
        close(d[1], 0.0);
        let d = o.offset_mas(-0.25).unwrap();
        close(d[0], -10.0);
        o.eccentricity = 0.999999;
        close(o.offset_mas(0.0).unwrap()[1], 10.0 * (1.0 - o.eccentricity));
        close(
            o.offset_mas(0.5).unwrap()[1],
            -10.0 * (1.0 + o.eccentricity),
        );
        assert!(o.offset_mas(1e-8).unwrap().iter().all(|x| x.is_finite()));
        o.eccentricity = 1.0;
        assert!(o.offset_mas(0.0).is_err());
    }
    #[test]
    fn vim_requires_flux_and_uses_inverse_flux() {
        let m = NonlinearMotion::Vim {
            offset: [10.0, 20.0],
            derivative: [2.0, -2.0],
        };
        assert_eq!(m.offset_mas(1.0, Some(0.5)).unwrap(), [12.0, 18.0]);
        assert_eq!(m.offset_mas(1.0, Some(1.0)).unwrap(), [0.0, 0.0]);
        assert_eq!(m.offset_mas(1.0, None), Err(MotionError::MissingFlux));
        assert!(m.offset_mas(1.0, Some(0.0)).is_err());
    }
    #[test]
    fn multiple_orbits_add_and_position_includes_epoch_offset() {
        let o = PhotocentreOrbit::from_campbell(10.0, 0.0, 0.0, 0.0, 365.25, 0.0, 0.0).unwrap();
        let model = NonlinearAstrometry {
            ra_rad: 0.0,
            dec_rad: 0.0,
            ref_epoch: 2017.5,
            proper_motion: [0.0, 0.0],
            motion: NonlinearMotion::Orbits {
                orbits: vec![o.clone(), o],
                acceleration: [0.0; 2],
                jerk: [0.0; 2],
            },
        };
        close(model.motion.offset_mas(0.0, None).unwrap()[1], 20.0);
        let p = model.position_at(2017.5, None).unwrap();
        close(p.dec, (20.0_f64.to_radians() / 3_600_000.0).atan());
        let json = serde_json::to_string(&model).unwrap();
        let restored: NonlinearAstrometry = serde_json::from_str(&json).unwrap();
        close(restored.position_at(2017.5, None).unwrap().dec, p.dec);
    }

    #[test]
    fn inclined_eccentric_orbit_matches_independent_campbell_oracle() {
        // Python bisection of Kepler's equation followed by true-anomaly
        // Campbell projection (no Thiele-Innes constants in the oracle).
        let orbit =
            PhotocentreOrbit::from_campbell(12.3, 0.7, 1.2, 0.9, 412.5, 0.73, 32.0).unwrap();
        for (year, east, north) in [
            (-2.0, -12.409671581089778, -4.665841950914741),
            (-0.1, -6.160658460940421, 6.671082878493142),
            (0.0, -0.151142535086886, 5.589304201362203),
            (0.25, -11.942508766156998, -4.741579242427405),
            (1.0, -7.69073699483155, 6.6281132413309125),
            (10.0, -9.368262439883035, 6.455599794952024),
        ] {
            let result = orbit.offset_mas(year).unwrap();
            close(result[0], east);
            close(result[1], north);
        }
    }
    #[test]
    fn accelerated_and_orbital_vim_flux_limits() {
        let m = NonlinearMotion::VimAcceleration {
            offset: [10.0, 20.0],
            proper_motion: [1.0, 2.0],
            acceleration_rho: 0.2,
            jerk: [6.0, 12.0],
            flux_factor_cms: 0.4,
        };
        let d = m.offset_mas(0.0, Some(1.0)).unwrap();
        close(d[0], -1.35);
        close(d[1], -2.7);
        let d = m.offset_mas(0.0, Some(0.5)).unwrap();
        close(d[0], -5.35);
        close(d[1], -10.7);
        let d = m.offset_mas(1.0, Some(1.0)).unwrap();
        close(d[0], -2.55);
        close(d[1], -5.1);
        assert_eq!(m.offset_mas(0.0, None), Err(MotionError::MissingFlux));
        let m = NonlinearMotion::VimOrbit {
            orbit: PhotocentreOrbit::from_campbell(10.0, 0.0, 0.0, 0.0, 365.25, 0.0, 0.0).unwrap(),
            flux_factor_cms: 0.5,
        };
        assert_eq!(m.offset_mas(0.0, Some(0.5)).unwrap(), [0.0, 0.0]);
        close(m.offset_mas(0.0, Some(1.0)).unwrap()[1], 5.0);
        assert_eq!(m.offset_mas(0.0, None), Err(MotionError::MissingFlux));
    }
}
