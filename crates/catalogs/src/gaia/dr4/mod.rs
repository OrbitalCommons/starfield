//! Gaia DR4 consolidated gaia_source astrometry, read from native Parquet.
//!
//! DR4 uses nested Parquet partitions, not the DR1–DR3 CSV downloader.
//! This is a projection for stellar positions, not a model of every DR4 product.
//! The row's reference epoch is preserved (DR4: J2017.5 TCB). Source identifiers
//! are only unique within a release. Non-single-star origins require their
//! corresponding model tables for propagation beyond a linear approximation.

use super::{GaiaCore, GaiaSource, Release, VarFlag};
use arrow::{
    array::{
        Array, BooleanArray, Float32Array, Float64Array, Int64Array, StringArray, UInt64Array,
    },
    record_batch::RecordBatch,
};
use parquet::arrow::{
    arrow_reader::{ParquetRecordBatchReader, ParquetRecordBatchReaderBuilder},
    ProjectionMask,
};
use starfield_core::data::source_utils::datastore::{Artifact, ArtifactKey, ContentCheck, Source};
use starfield_core::{Result, StarfieldError};
pub mod nss;

use std::{fs::File, path::Path};

/// Official DR4 consolidated main catalog directory.
pub const BASE_URL: &str = "https://cdn.gea.esac.esa.int/Gaia/gdr4/GaiaSource/";

/// A DR4 position/photometry projection with retained model provenance.
#[derive(Debug, Clone)]
pub struct Dr4Entry {
    pub core: GaiaCore,
    pub radial_velocity: Option<f64>,
    pub ruwe: Option<f32>,
    pub astrometry_origin: String,
    pub winning_source_id_astro: u64,
    pub unreliable_astrometry: Option<bool>,
    pub unreliable_g_photometry: Option<bool>,
}

impl GaiaSource for Dr4Entry {
    fn core(&self) -> &GaiaCore {
        &self.core
    }
    fn release(&self) -> Release {
        Release::Dr4
    }
}

impl Dr4Entry {
    /// Whether the astrometry is a single-star position/proper-motion model.
    /// Other origins need non-linear model parameters this projection omits.
    pub fn has_linear_astrometry(&self) -> bool {
        matches!(
            self.astrometry_origin.as_str(),
            "all_source_astrometry" | "gaia_source_environment" | "crowded_field_source"
        )
    }
}

fn error(message: impl std::fmt::Display) -> StarfieldError {
    StarfieldError::DataError(format!("Gaia DR4: {message}"))
}

/// Describe an official Parquet partition, thumbnail, or checksum manifest.
/// Paths are relative to GaiaSource; nested partition paths are allowed,
/// traversal, absolute paths, URL queries and alternate hosts are rejected.
pub fn artifact(relative_path: &str) -> Result<Artifact> {
    artifact_for(Dr4Table::GaiaSource, relative_path)
}

/// DR4 tables required for position and nonlinear photocentre propagation.
#[derive(Debug, Clone, Copy)]
pub enum Dr4Table {
    GaiaSource,
    Acceleration,
    TwoBodyOrbit,
    MultipleOrbits,
    Vim,
}
impl Dr4Table {
    /// Relative ESA bulk directory, with case preserved.
    pub fn archive_directory(self) -> &'static str {
        match self {
            Self::GaiaSource => "GaiaSource",
            Self::Acceleration => "Non-single_stars/NssAccelerationAstro",
            Self::TwoBodyOrbit => "Non-single_stars/NssTwoBodyOrbit",
            Self::MultipleOrbits => "Non-single_stars/NssMultipleOrbits",
            Self::Vim => "Non-single_stars/NssVimFl",
        }
    }
}

/// Checked descriptor for a DR4 main-source or NSS partition/manifest.
/// Cache keys normalize the archive's region= directory to region- because
/// datastore artifact keys exclude equals signs. The accepted archive path
/// grammar makes that mapping unambiguous.
pub fn artifact_for(table: Dr4Table, relative_path: &str) -> Result<Artifact> {
    let path = relative_path.strip_prefix("./").unwrap_or(relative_path);
    let directory = table.archive_directory();
    let filename_prefix = directory.rsplit('/').next().unwrap();
    let pattern = format!(
        r"^data/region=[0-9]+/sector_[0-9]+/{}_[0-9_]+\.parquet$",
        filename_prefix
    );
    let valid = path == "_MD5SUM.txt"
        || matches!(table, Dr4Table::GaiaSource) && path == "_thumbnail.parquet"
        || regex::Regex::new(&pattern).map_err(error)?.is_match(path);
    if !valid {
        return Err(error(
            "expected official relative DR4 partition path or manifest",
        ));
    }
    let key_directory = match table {
        Dr4Table::GaiaSource => "gaia_source",
        Dr4Table::Acceleration => "nss_acceleration_astro",
        Dr4Table::TwoBodyOrbit => "nss_two_body_orbit",
        Dr4Table::MultipleOrbits => "nss_multiple_orbits",
        Dr4Table::Vim => "nss_vim_fl",
    };
    let mut artifact = Artifact::new(
        ArtifactKey::new(format!(
            "gaia/dr4/{key_directory}/{}",
            path.replace('=', "-")
        ))
        .map_err(error)?,
        vec![Source::new(format!(
            "https://cdn.gea.esac.esa.int/Gaia/gdr4/{directory}/{path}"
        ))],
    )
    .with_check(if path.ends_with(".parquet") {
        ContentCheck::magic(vec![b"PAR1".to_vec()], false)
    } else {
        ContentCheck::NotHtml
    });
    artifact.provenance.description = format!("Gaia DR4 {key_directory}");
    artifact.provenance.license = "ESA Gaia data: free use with the DPAC acknowledgement".into();
    Ok(artifact)
}

const COLUMNS: &[&str] = &[
    "source_id",
    "solution_id",
    "ref_epoch",
    "ra",
    "ra_error",
    "dec",
    "dec_error",
    "parallax",
    "parallax_error",
    "pmra",
    "pmra_error",
    "pmdec",
    "pmdec_error",
    "ra_dec_corr",
    "phot_g_mean_mag",
    "radial_velocity",
    "ruwe",
    "astrometry_origin",
    "winning_source_id_astro",
    "unreliable_astrometry",
    "unreliable_g_photometry",
];

/// Streaming reader of DR4 Parquet rows, projecting only astrometry columns.
/// Missing required columns and malformed values return errors. Null/non-finite
/// G magnitudes and rows fainter than the limit are excluded.
pub struct Dr4Reader {
    reader: ParquetRecordBatchReader,
    batch: Option<RecordBatch>,
    row: usize,
    mag_limit: f64,
}

impl Dr4Reader {
    /// Open a downloaded partition or the official thumbnail.
    pub fn open(path: impl AsRef<Path>, mag_limit: f64) -> Result<Self> {
        if mag_limit.is_nan() {
            return Err(error("magnitude limit is NaN"));
        }
        let builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?).map_err(error)?;
        for name in COLUMNS {
            builder.schema().index_of(name).map_err(error)?;
        }
        let indices: Vec<_> = builder
            .schema()
            .fields()
            .iter()
            .enumerate()
            .filter_map(|(i, f)| COLUMNS.contains(&f.name().as_str()).then_some(i))
            .collect();
        let mask = ProjectionMask::roots(builder.parquet_schema(), indices);
        let reader = builder
            .with_projection(mask)
            .with_batch_size(8192)
            .build()
            .map_err(error)?;
        Ok(Self {
            reader,
            batch: None,
            row: 0,
            mag_limit,
        })
    }
}

impl Iterator for Dr4Reader {
    type Item = Result<Dr4Entry>;
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if self.batch.as_ref().is_none_or(|b| self.row >= b.num_rows()) {
                self.batch = match self.reader.next()? {
                    Ok(b) => Some(b),
                    Err(e) => return Some(Err(error(e))),
                };
                self.row = 0;
            }
            let batch = self.batch.as_ref().unwrap();
            let row = self.row;
            self.row += 1;
            let mag = match number(batch, "phot_g_mean_mag", row) {
                Ok(Some(m)) if m.is_finite() && m <= self.mag_limit => m,
                Ok(_) => continue,
                Err(e) => return Some(Err(e)),
            };
            return Some(entry(batch, row, mag));
        }
    }
}

fn column<'a>(b: &'a RecordBatch, name: &str) -> Result<&'a dyn Array> {
    b.column_by_name(name)
        .map(|a| a.as_ref())
        .ok_or_else(|| error(format!("missing {name}")))
}
fn number(b: &RecordBatch, name: &str, row: usize) -> Result<Option<f64>> {
    let a = column(b, name)?;
    if a.is_null(row) {
        return Ok(None);
    }
    if let Some(a) = a.as_any().downcast_ref::<Float64Array>() {
        return Ok(Some(a.value(row)));
    }
    if let Some(a) = a.as_any().downcast_ref::<Float32Array>() {
        return Ok(Some(a.value(row) as f64));
    }
    Err(error(format!("{name} must be a floating-point column")))
}
fn required(b: &RecordBatch, name: &str, row: usize) -> Result<f64> {
    number(b, name, row)?
        .filter(|n| n.is_finite())
        .ok_or_else(|| error(format!("null/non-finite {name}")))
}
fn id(b: &RecordBatch, name: &str, row: usize) -> Result<u64> {
    let a = column(b, name)?;
    if a.is_null(row) {
        return Err(error(format!("null {name}")));
    }
    if let Some(a) = a.as_any().downcast_ref::<UInt64Array>() {
        return Ok(a.value(row));
    }
    if let Some(a) = a.as_any().downcast_ref::<Int64Array>() {
        return u64::try_from(a.value(row)).map_err(error);
    }
    Err(error(format!("{name} must be an integer column")))
}
fn boolean(b: &RecordBatch, name: &str, row: usize) -> Result<Option<bool>> {
    let a = column(b, name)?;
    let a = a
        .as_any()
        .downcast_ref::<BooleanArray>()
        .ok_or_else(|| error(format!("{name} must be boolean")))?;
    Ok((!a.is_null(row)).then(|| a.value(row)))
}
fn entry(b: &RecordBatch, row: usize, mag: f64) -> Result<Dr4Entry> {
    let a = column(b, "astrometry_origin")?;
    let a = a
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| error("astrometry_origin must be a string"))?;
    if a.is_null(row) {
        return Err(error("null astrometry_origin"));
    }
    let ra = required(b, "ra", row)?;
    let dec = required(b, "dec", row)?;
    if !(0.0..360.0).contains(&ra) || !(-90.0..=90.0).contains(&dec) {
        return Err(error("invalid sky position"));
    }
    Ok(Dr4Entry {
        core: GaiaCore {
            source_id: id(b, "source_id", row)?,
            solution_id: id(b, "solution_id", row)?,
            ref_epoch: required(b, "ref_epoch", row)?,
            random_index: None,
            ra,
            dec,
            ra_error: required(b, "ra_error", row)? as f32,
            dec_error: required(b, "dec_error", row)? as f32,
            ra_dec_corr: number(b, "ra_dec_corr", row)?.map(|n| n as f32),
            parallax: number(b, "parallax", row)?,
            parallax_error: number(b, "parallax_error", row)?.map(|n| n as f32),
            pmra: number(b, "pmra", row)?,
            pmra_error: number(b, "pmra_error", row)?.map(|n| n as f32),
            pmdec: number(b, "pmdec", row)?,
            pmdec_error: number(b, "pmdec_error", row)?.map(|n| n as f32),
            phot_g_mean_mag: mag,
            // Not loaded by this astrometry projection.
            l: f64::NAN,
            b: f64::NAN,
            ecl_lon: f64::NAN,
            ecl_lat: f64::NAN,
            phot_g_mean_flux: None,
            phot_g_mean_flux_error: None,
            phot_g_n_obs: None,
            phot_variable_flag: VarFlag::NotAvailable,
            astrometric_n_obs_al: None,
            astrometric_excess_noise: None,
            astrometric_excess_noise_sig: None,
            astrometric_primary_flag: None,
            duplicated_source: None,
            matched_observations: None,
        },
        radial_velocity: number(b, "radial_velocity", row)?,
        ruwe: number(b, "ruwe", row)?.map(|n| n as f32),
        astrometry_origin: a.value(row).to_owned(),
        winning_source_id_astro: id(b, "winning_source_id_astro", row)?,
        unreliable_astrometry: boolean(b, "unreliable_astrometry", row)?,
        unreliable_g_photometry: boolean(b, "unreliable_g_photometry", row)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("data/gaia/dr4/thumbnail-eight.parquet")
    }
    #[test]
    fn reads_official_dr4_parquet_projection() {
        let rows = Dr4Reader::open(fixture(), f64::INFINITY)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(rows.len(), 8);
        let first = &rows[0];
        assert_eq!(first.core.source_id, 3490472677434752);
        assert_eq!(first.core.ref_epoch, 2017.5);
        assert!((first.core.ra - 46.44496478160871).abs() < 1e-12);
        assert!((first.core.dec - 4.391208075939117).abs() < 1e-12);
        assert!(first.has_linear_astrometry());
        assert_eq!(first.release(), Release::Dr4);
        assert_eq!(Dr4Reader::open(fixture(), 0.0).unwrap().count(), 0);
    }
    #[test]
    fn artifacts_preserve_nested_paths_and_reject_traversal() {
        let a = artifact("./data/region=000/sector_001/GaiaSource_000_001_001.parquet").unwrap();
        assert_eq!(
            a.key.as_str(),
            "gaia/dr4/gaia_source/data/region-000/sector_001/GaiaSource_000_001_001.parquet"
        );
        for bad in [
            "../evil.parquet",
            "/data/a.parquet",
            "data/../a.parquet",
            "data/a.parquet?x",
            "https://example.com/a.parquet",
        ] {
            assert!(artifact(bad).is_err(), "{bad}");
        }
        assert!(artifact("_MD5SUM.txt").is_ok());
        assert!(Dr4Reader::open(fixture(), f64::NAN).is_err());
    }
}
