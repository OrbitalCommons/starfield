//! Barycentric radial-velocity correction for a distant ICRS target.
use super::GeographicPosition;
use crate::constants::{AU_M, C, DAY_S, GM_EARTH, GM_JUPITER, GM_MOON, GM_SUN};
use crate::positions::Ephemeris;
use crate::{Result, StarfieldError, Time};
use nalgebra::Vector3;

/// Barycentric RV correction in m/s, using the kernel-free analytic ephemeris.
///
/// RA and Dec are the target's ICRS direction in degrees at observation time.
/// The returned optical-convention velocity is `c * z_b`. For an observed
/// optical RV `v`, apply `v + correction + v * correction / c`.
/// A positive correction compensates for observer motion toward the target.
///
/// Includes orbital/diurnal motion, Lorentz time dilation and the gravitational
/// potentials of the Sun, Earth, Moon and Jupiter system. Uses the distant-source
/// limit of Wright & Eastman (2014), Eq. 28, as in Astropy: no source parallax,
/// source space motion, Shapiro delay or finite-distance light-time terms.
/// Supply an updated direction yourself when proper motion matters.
///
/// Accuracy depends on the analytic ephemeris and the `Time`'s Earth-orientation
/// data; this is not a guarantee of cm/s accuracy for arbitrary dates. Invalid
/// inputs or an ephemeris failure produce NaN. Use
/// [`rv_correction_mps_with_ephemeris`] for checked errors or an SPK ephemeris.
#[cfg(feature = "analytic")]
pub fn rv_correction_mps(
    observer: &GeographicPosition,
    time: &Time,
    ra_deg: f64,
    dec_deg: f64,
) -> f64 {
    rv_correction_mps_with_ephemeris(
        observer,
        time,
        ra_deg,
        dec_deg,
        &mut crate::analyticlib::AnalyticEphemeris::new(),
    )
    .unwrap_or(f64::NAN)
}

/// Checked barycentric RV correction with a caller-supplied ephemeris.
///
/// Returns m/s in the optical convention (`c * z_b`); apply to an observed
/// optical RV `v` as `v + correction + v * correction / c`. RA/Dec are an ICRS
/// direction in degrees, without apparent aberration. This is the distant-source
/// form of [Wright & Eastman Eq. 28](https://arxiv.org/abs/1409.4774), including
/// Lorentz and Sun/Earth/Moon/Jupiter gravitational terms. Source motion,
/// parallax, Shapiro delay and finite-distance light-time terms are omitted.
///
/// Requires Earth, Sun, Moon and `jupiter barycenter` states. Works without the
/// `analytic` feature, including with `SpiceKernel`. Missing bodies and kernel
/// coverage errors propagate as [`StarfieldError::EphemerisError`]. Nonfinite
/// coordinates/time, an invalid observer radius, or nonphysical states return
/// an error. The observer is terrestrial; the supplied `Time` controls UT1 and
/// polar motion. SPK precision does not replace accurate Earth-orientation data.
pub fn rv_correction_mps_with_ephemeris<E: Ephemeris + ?Sized>(
    observer: &GeographicPosition,
    time: &Time,
    ra_deg: f64,
    dec_deg: f64,
    ephemeris: &mut E,
) -> Result<f64> {
    let invalid = || {
        StarfieldError::CalculationError("invalid RV correction input or ephemeris state".into())
    };
    let radius_m = observer.itrs_xyz.norm() * AU_M;
    if !ra_deg.is_finite()
        || !dec_deg.is_finite()
        || dec_deg.abs() > 90.0
        || !time.tdb().is_finite()
        || !radius_m.is_finite()
        || radius_m <= 0.0
    {
        return Err(invalid());
    }
    let position = observer.at(time, ephemeris)?;
    let earth = ephemeris.body_at("earth", time)?;
    // GM constants are km³/s², distances below are metres.
    let mut potential = GM_EARTH * 1e9 / radius_m;
    for (name, gm) in [
        ("sun", GM_SUN),
        ("moon", GM_MOON),
        ("jupiter barycenter", GM_JUPITER),
    ] {
        // Match Astropy's geocentric distances for the external-body potential.
        let distance_m = (ephemeris.body_at(name, time)?.position - earth.position).norm() * AU_M;
        if !distance_m.is_finite() || distance_m <= 0.0 {
            return Err(invalid());
        }
        potential += gm * 1e9 / distance_m;
    }
    let (ra, dec) = (ra_deg.rem_euclid(360.0).to_radians(), dec_deg.to_radians());
    let direction = Vector3::new(dec.cos() * ra.cos(), dec.cos() * ra.sin(), dec.sin());
    let beta = position.velocity * (AU_M / DAY_S / C);
    let beta2 = beta.norm_squared();
    let gravitational_factor = 1.0 - potential / (C * C);
    if !beta2.is_finite()
        || beta2 >= 1.0
        || !gravitational_factor.is_finite()
        || gravitational_factor <= 0.0
    {
        return Err(invalid());
    }
    let gamma = 1.0 / (1.0 - beta2).sqrt();
    Ok((gamma * (1.0 + beta.dot(&direction)) / gravitational_factor - 1.0) * C)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::time::Timescale;
    use crate::toposlib::WGS84;

    fn check_oracle<E: Ephemeris>(csv: &str, eph: &mut E) {
        let ts = Timescale::default();
        let (mut worst, mut classical_gap, mut timing_control) = (0.0_f64, 0.0_f64, 0.0_f64);
        let mut count = 0;
        for line in csv.lines().filter(|s| !s.starts_with('#')).skip(1) {
            let f: Vec<f64> = line.split(',').map(|s| s.parse().unwrap()).collect();
            let t = ts.utc((f[0] as i32, f[1] as u32, f[2] as u32, f[3] as u32, 0, 0.0));
            let site = WGS84.latlon(f[4], f[5], f[6]);
            let got = rv_correction_mps_with_ephemeris(&site, &t, f[7], f[8], eph).unwrap();
            let error = (got - f[9]).abs();
            assert!(error < 0.06, "{line}: got {got}, error {error} m/s");
            worst = worst.max(error);
            classical_gap = classical_gap.max((f[11] - f[9]).abs());
            timing_control = timing_control.max((f[10] - f[9]).abs());
            count += 1;
        }
        assert!(count >= 216);
        // The oracle resolves both a missing relativistic term and a UTC/TT mix-up.
        assert!(classical_gap > 4.0);
        assert!(timing_control > 1.0);
        eprintln!("RV oracle: {count} rows; worst {worst:.6} m/s; classical gap {classical_gap:.6}; timing control {timing_control:.6}");
    }

    #[test]
    #[cfg(feature = "analytic")]
    fn astropy_oracle_with_timing_and_classical_controls() {
        check_oracle(
            include_str!("rv_astropy.csv"),
            &mut crate::analyticlib::AnalyticEphemeris::new(),
        );
        let site = WGS84.latlon(19.8283, -155.4783, 4160.0);
        let t = Timescale::default().utc((2016, 6, 4, 0, 0, 0.0));
        let checked = rv_correction_mps_with_ephemeris(
            &site,
            &t,
            4.88375,
            35.0436389,
            &mut crate::analyticlib::AnalyticEphemeris::new(),
        )
        .unwrap();
        assert_eq!(checked, rv_correction_mps(&site, &t, 4.88375, 35.0436389));
        assert!(rv_correction_mps(&site, &t, f64::NAN, 0.0).is_nan());
    }

    #[test]
    #[ignore = "Generate full oracle with devops/generate_rv_fixture.py --full --output /tmp/rv-full.csv first"]
    #[cfg(feature = "analytic")]
    fn full_astropy_grid() {
        check_oracle(
            &std::fs::read_to_string("/tmp/rv-full.csv").unwrap(),
            &mut crate::analyticlib::AnalyticEphemeris::new(),
        );
    }

    #[test]
    fn spk_oracle_without_analytic_feature() {
        let mut kernel = crate::jplephem::kernel::SpiceKernel::open("test_data/de421.bsp").unwrap();
        check_oracle(include_str!("rv_astropy.csv"), &mut kernel);
    }

    struct MissingBody;
    impl Ephemeris for MissingBody {
        type Body = ();
        fn resolve(&self, _: &str) -> crate::jplephem::errors::Result<(i32, ())> {
            Err(crate::jplephem::JplephemError::BodyNotFound {
                center: 0,
                target: 399,
            })
        }
        fn state_km(
            &mut self,
            _: &(),
            _: f64,
        ) -> crate::jplephem::errors::Result<(Vector3<f64>, Vector3<f64>)> {
            unreachable!("resolve must fail first")
        }
    }

    #[test]
    fn checked_api_validates_inputs_and_preserves_ephemeris_errors() {
        let t = Timescale::default().utc((2020, 1, 1, 0, 0, 0.0));
        let site = WGS84.latlon(0.0, 0.0, 0.0);
        assert!(matches!(
            rv_correction_mps_with_ephemeris(&site, &t, 0.0, 0.0, &mut MissingBody),
            Err(StarfieldError::EphemerisError(_))
        ));
        for (ra, dec) in [(f64::NAN, 0.0), (0.0, 91.0), (0.0, f64::INFINITY)] {
            assert!(matches!(
                rv_correction_mps_with_ephemeris(&site, &t, ra, dec, &mut MissingBody),
                Err(StarfieldError::CalculationError(_))
            ));
        }
    }
}
