//! Native DR4 NSS Parquet ingestion. Astrometric solution types are decoded;
//! purely spectroscopic/eclipsing types have no sky-plane orbit and are skipped.
//! Unknown astrometric types are errors rather than silent linear fallbacks.

use super::{column, error, id, number, required};
use arrow::array::Array;
use arrow::array::StringArray;
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde::{Deserialize, Serialize};
use starfield_core::{
    coordinates::nonlinear::{NonlinearAstrometry, NonlinearMotion, PhotocentreOrbit},
    Result,
};
use std::{fs::File, path::Path};

/// Parameters from a model table, before joining to gaia_source.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NssModel {
    pub source_id: u64,
    pub solution_type: String,
    pub astrometry: NonlinearAstrometry,
    /// Missing in some DR4 VIM products. Callers may supply a measured flux
    /// ratio directly; never substitute instrumental counts or assume one.
    pub reference_flux_g: Option<f64>,
}
fn pair(b: &RecordBatch, r: usize, a: &str, c: &str) -> Result<[f64; 2]> {
    Ok([required(b, a, r)?, required(b, c, r)?])
}
fn orbit(b: &RecordBatch, r: usize, s: &str) -> Result<PhotocentreOrbit> {
    let n = |name: &str| required(b, &format!("{name}{s}"), r);
    let period = n("period")?;
    let eccentricity = n("eccentricity")?;
    let periastron = n("t_periastron")?;
    let constants = [
        "a_thiele_innes",
        "b_thiele_innes",
        "f_thiele_innes",
        "g_thiele_innes",
    ];
    if constants
        .iter()
        .all(|name| number(b, &format!("{name}{s}"), r).ok().flatten().is_some())
    {
        let o = PhotocentreOrbit {
            a: n(constants[0])?,
            b: n(constants[1])?,
            f: n(constants[2])?,
            g: n(constants[3])?,
            period_days: period,
            eccentricity,
            periastron_days: periastron,
        };
        o.validate().map_err(error)?;
        Ok(o)
    } else {
        PhotocentreOrbit::from_campbell(
            n("semi_major_axis")?,
            n("arg_periastron")?.to_radians(),
            n("pos_ascending_node")?.to_radians(),
            n("inclination")?.to_radians(),
            period,
            eccentricity,
            periastron,
        )
        .map_err(error)
    }
}
fn parse(b: &RecordBatch, r: usize) -> Result<Option<NssModel>> {
    let a = column(b, "solution_type")?;
    let a = a
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| error("solution_type is not string"))?;
    if a.is_null(r) {
        return Err(error("null solution_type"));
    }
    let kind = a.value(r);
    let acc = || pair(b, r, "acceleration_ra", "acceleration_dec");
    let jerk = || {
        pair(
            b,
            r,
            "derivative_acceleration_ra",
            "derivative_acceleration_dec",
        )
    };
    let motion = match kind {
        "Jerk" | "JerkColour" => NonlinearMotion::Acceleration {
            acceleration: acc()?,
            jerk: jerk()?,
        },
        "Acceleration" | "Acceleration7" => NonlinearMotion::Acceleration {
            acceleration: acc()?,
            jerk: [0.0; 2],
        },
        "Orbital"
        | "OrbitalAlternative"
        | "OrbitalPoorlyConstrained"
        | "AstroSpectroSB1"
        | "AstroSpectroSB2" => NonlinearMotion::Orbits {
            orbits: vec![orbit(b, r, "")?],
            acceleration: [0.0; 2],
            jerk: [0.0; 2],
        },
        "OrbitalAlternativeAcceleration" => NonlinearMotion::Orbits {
            orbits: vec![orbit(b, r, "")?],
            acceleration: acc()?,
            jerk: [0.0; 2],
        },
        "OrbitalAlternativeJerk" => NonlinearMotion::Orbits {
            orbits: vec![orbit(b, r, "")?],
            acceleration: acc()?,
            jerk: jerk()?,
        },
        "OrbitalAlternativeMultiple" => NonlinearMotion::Orbits {
            orbits: vec![orbit(b, r, "")?, orbit(b, r, "2")?],
            acceleration: [0.0; 2],
            jerk: [0.0; 2],
        },
        "VIMF" | "VIML" => NonlinearMotion::Vim {
            offset: pair(b, r, "vim_d_ra", "vim_d_dec")?,
            derivative: if kind == "VIML" {
                pair(b, r, "derivative_vim_d_ra", "derivative_vim_d_dec")?
            } else {
                [0.0; 2]
            },
        },
        "VIMA2" | "VIMA4" => NonlinearMotion::VimAcceleration {
            offset: pair(b, r, "d_ra_var_bary", "d_dec_var_bary")?,
            proper_motion: pair(b, r, "pm_ra_var_bary", "pm_dec_var_bary")?,
            acceleration_rho: required(b, "acceleration_rho", r)?,
            jerk: if kind == "VIMA4" {
                pair(
                    b,
                    r,
                    "derivative_acceleration_ra_var",
                    "derivative_acceleration_dec_var",
                )?
            } else {
                [0.0; 2]
            },
            flux_factor_cms: required(b, "flux_factor_cms_vim", r)?,
        },
        "VIMO" => NonlinearMotion::VimOrbit {
            orbit: orbit(b, r, "")?,
            flux_factor_cms: required(b, "flux_factor_cms_vim", r)?,
        },
        // No astrometric photocentre model is published for these types.
        "SB1"
        | "SB2"
        | "SB1ScanAngleK1"
        | "SB1ScanAngleK2"
        | "SB2ScanAngleK1"
        | "SB2ScanAngleK2"
        | "Pulsation"
        | "EclipsingBinary"
        | "EclipsingSpectroSB1"
        | "EclipsingSpectroSB2"
        | "SB1SB1"
        | "SB1TrendSB1"
        | "SB2SB1"
        | "SB2TrendSB1" => return Ok(None),
        _ => return Err(error(format!("unsupported NSS solution_type {kind}"))),
    };
    let astrometry = NonlinearAstrometry {
        ra_rad: required(b, "ra", r)?.to_radians(),
        dec_rad: required(b, "dec", r)?.to_radians(),
        ref_epoch: 2017.5,
        proper_motion: pair(b, r, "pmra", "pmdec")?,
        motion,
    };
    // Validate using an explicit ratio only for this parameter check, not a
    // prediction. Actual VIM evaluation still requires caller-supplied flux.
    astrometry.position_at(2017.5, Some(1.0)).map_err(error)?;
    let reference_flux_g = if b.column_by_name("ref_flux_g").is_some() {
        number(b, "ref_flux_g", r)?
    } else {
        None
    };
    Ok(Some(NssModel {
        source_id: id(b, "source_id", r)?,
        solution_type: kind.to_owned(),
        astrometry,
        reference_flux_g,
    }))
}

/// Read astrometric NSS models from a native Parquet partition.
/// Use gaia_source.astrometry_origin plus winning_source_id_astro to select
/// the right table/row. Do not join an arbitrary model solely by source ID.
pub fn read_models(path: impl AsRef<Path>) -> Result<Vec<NssModel>> {
    let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)
        .map_err(error)?
        .with_batch_size(8192)
        .build()
        .map_err(error)?;
    let mut models = Vec::new();
    for batch in reader {
        let batch = batch.map_err(error)?;
        for r in 0..batch.num_rows() {
            if let Some(model) = parse(&batch, r)? {
                models.push(model);
            }
        }
    }
    Ok(models)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn real_dr4_model_partitions() {
        for (name, count) in [
            ("NssAccelerationAstro", 1),
            ("NssTwoBodyOrbit", 5),
            ("NssMultipleOrbits", 3),
            ("NssVimFl", 2),
        ] {
            let path =
                Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("data/gaia/dr4/{name}.parquet"));
            let models = read_models(path).unwrap();
            assert_eq!(models.len(), count, "{name}");
            for model in models {
                let p = model.astrometry.position_at(2018.5, Some(1.1)).unwrap();
                assert!(p.ra.is_finite() && p.dec.is_finite());
            }
        }
    }
}
