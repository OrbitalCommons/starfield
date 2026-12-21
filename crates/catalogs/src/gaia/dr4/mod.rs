//! Gaia DR4 consolidated gaia_source astrometry, read from native Parquet.
//!
//! DR4 uses nested Parquet partitions, not the DR1–DR3 CSV downloader.
//! This is a projection for stellar positions, not a model of every DR4 product.
//! The row's reference epoch is preserved (DR4: J2017.5 TCB). Source identifiers
//! are only unique within a release. Non-single-star origins require their
//! corresponding model tables for propagation beyond a linear approximation.

pub use super::dr3::BpRpPhotometry;
use super::{GaiaCore, GaiaSource, Release, VarFlag};
use arrow::{
    array::{
        Array, BooleanArray, Float32Array, Float64Array, Int32Array, Int64Array, StringArray,
        UInt64Array,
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
pub mod partitions;
pub use partitions::{Dr4Partition, Dr4PartitionIndex, Dr4Region, SkySelection};

use std::{fs::File, ops::Range, path::Path};

/// Official DR4 consolidated main catalog directory.
pub const BASE_URL: &str = "https://cdn.gea.esac.esa.int/Gaia/gdr4/GaiaSource/";

/// A DR4 position/photometry projection with retained model provenance.
///
/// `core` carries every GaiaCore column DR4 publishes. DR4 has no
/// `duplicated_source`, `astrometric_excess_noise_sig` or
/// `matched_observations`, so those stay `None`.
#[derive(Debug, Clone)]
pub struct Dr4Entry {
    pub core: GaiaCore,
    pub radial_velocity: Option<f64>,
    pub ruwe: Option<f32>,
    pub astrometry_origin: String,
    pub winning_source_id_astro: u64,
    pub unreliable_astrometry: Option<bool>,
    pub unreliable_g_photometry: Option<bool>,
    /// Solved-parameter code: 3 (2-parameter), 31 (5-parameter) or
    /// 95 (6-parameter, pseudocolour solved).
    pub astrometric_params: Option<u32>,
    /// Astrometrically estimated effective wavenumber, µm⁻¹ (6-parameter solutions).
    pub pseudocolour: Option<f32>,
    /// Uncertainty of `pseudocolour`, µm⁻¹.
    pub pseudocolour_error: Option<f32>,
    /// Correlations between the astrometric parameters.
    pub correlations: Dr4Correlations,
    /// Tentative parallax bias, mas.
    pub tentative_parallax_bias: Option<f64>,
    /// Effective wavenumber used in the astrometric solution, µm⁻¹.
    pub nu_eff_used_in_astrometry: Option<f32>,
    /// Radial velocity used in the astrometric solution, km/s.
    pub rv_used_in_astrometry: Option<f32>,
    /// BP/RP integrated photometry, present when either mean magnitude is.
    /// DR4 has no `bp_g`, `g_rp`, `phot_bp_rp_excess_factor` or
    /// `phot_proc_mode`; those stay `None`.
    pub bp_rp: Option<BpRpPhotometry>,
    /// Astrometric and image-parameter quality indicators.
    pub quality: Dr4Quality,
}

/// Dimensionless correlation coefficients from DR4 `gaia_source`.
/// The pseudocolour terms are only published for 6-parameter solutions.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Dr4Correlations {
    pub ra_dec: Option<f32>,
    pub ra_parallax: Option<f32>,
    pub ra_pmra: Option<f32>,
    pub ra_pmdec: Option<f32>,
    pub dec_parallax: Option<f32>,
    pub dec_pmra: Option<f32>,
    pub dec_pmdec: Option<f32>,
    pub parallax_pmra: Option<f32>,
    pub parallax_pmdec: Option<f32>,
    pub pmra_pmdec: Option<f32>,
    pub ra_pseudocolour: Option<f32>,
    pub dec_pseudocolour: Option<f32>,
    pub parallax_pseudocolour: Option<f32>,
    pub pmra_pseudocolour: Option<f32>,
    pub pmdec_pseudocolour: Option<f32>,
}

/// DR4 astrometric and image-parameter quality indicators.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Dr4Quality {
    /// Longest semi-major axis of the 5-D error ellipsoid, mas.
    pub astrometric_sigma5d_max: Option<f32>,
    pub visibility_periods_used: Option<u32>,
    /// Percentage of windows with more than one IPD peak.
    pub ipd_frac_multi_peak: Option<u32>,
    pub ipd_gof_harmonic_amplitude: Option<f32>,
    /// Blended-source flag, as published (integer).
    pub blended: Option<i32>,
    pub astrometric_gof_al: Option<f32>,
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

    /// Covariance of (ra*, dec, parallax, pmra, pmdec), built as
    /// `C[i][j] = σ_i σ_j ρ_ij` from the published errors and correlations.
    ///
    /// Units: ra* = Δα cos δ and dec in mas, parallax in mas, proper motions
    /// in mas/yr, so the blocks are mas², mas²/yr and mas²/yr². For
    /// 6-parameter solutions this is the marginal 5×5 block (pseudocolour
    /// dropped). `None` unless all five errors and ten correlations are
    /// present, e.g. for 2-parameter solutions.
    pub fn covariance_5x5(&self) -> Option<[[f64; 5]; 5]> {
        let c = &self.core;
        let k = &self.correlations;
        let sigma = [
            Some(c.ra_error),
            Some(c.dec_error),
            c.parallax_error,
            c.pmra_error,
            c.pmdec_error,
        ];
        let rho = [
            [k.ra_dec, k.ra_parallax, k.ra_pmra, k.ra_pmdec],
            [k.dec_parallax, k.dec_pmra, k.dec_pmdec, None],
            [k.parallax_pmra, k.parallax_pmdec, None, None],
            [k.pmra_pmdec, None, None, None],
        ];
        let mut sigma_f64 = [0.0; 5];
        for (s, v) in sigma_f64.iter_mut().zip(sigma) {
            *s = f64::from(v?);
        }
        let mut cov = [[0.0; 5]; 5];
        for i in 0..5 {
            cov[i][i] = sigma_f64[i] * sigma_f64[i];
            for j in i + 1..5 {
                let r = f64::from(rho[i][j - i - 1]?);
                cov[i][j] = sigma_f64[i] * sigma_f64[j] * r;
                cov[j][i] = cov[i][j];
            }
        }
        Some(cov)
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
        r"^data/region=[0-9AB][0-3]*/sector_[0-9]+/{}_[0-9AB_]+\.parquet$",
        filename_prefix
    );
    let valid = path == "_MD5SUM.txt"
        || path == "_data_file_sizes.txt"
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
    "random_index",
    "l",
    "b",
    "ecl_lon",
    "ecl_lat",
    "phot_g_mean_flux",
    "phot_g_mean_flux_error",
    "phot_g_n_obs",
    "phot_variable_flag",
    "astrometric_n_obs_al",
    "astrometric_excess_noise",
    "astrometric_primary_flag",
    "astrometric_params",
    "pseudocolour",
    "pseudocolour_error",
    "ra_parallax_corr",
    "ra_pmra_corr",
    "ra_pmdec_corr",
    "dec_parallax_corr",
    "dec_pmra_corr",
    "dec_pmdec_corr",
    "parallax_pmra_corr",
    "parallax_pmdec_corr",
    "pmra_pmdec_corr",
    "ra_pseudocolour_corr",
    "dec_pseudocolour_corr",
    "parallax_pseudocolour_corr",
    "pmra_pseudocolour_corr",
    "pmdec_pseudocolour_corr",
    "tentative_parallax_bias",
    "nu_eff_used_in_astrometry",
    "rv_used_in_astrometry",
    "phot_bp_mean_mag",
    "phot_bp_mean_flux",
    "phot_bp_mean_flux_error",
    "phot_bp_n_obs",
    "phot_rp_mean_mag",
    "phot_rp_mean_flux",
    "phot_rp_mean_flux_error",
    "phot_rp_n_obs",
    "bp_rp",
    "astrometric_sigma5d_max",
    "visibility_periods_used",
    "ipd_frac_multi_peak",
    "ipd_gof_harmonic_amplitude",
    "blended",
    "astrometric_gof_al",
];

/// Streaming reader of DR4 Parquet rows, projecting only the columns
/// [`Dr4Entry`] loads (68 of the 123 `gaia_source` columns).
/// Missing required columns and malformed values return errors. Null/non-finite
/// G magnitudes and rows fainter than the limit are excluded.
pub struct Dr4Reader {
    reader: ParquetRecordBatchReader,
    batch: Option<RecordBatch>,
    row: usize,
    mag_limit: f64,
    selection: Option<SkySelection>,
}

impl Dr4Reader {
    /// Open a downloaded partition or the official thumbnail.
    pub fn open(path: impl AsRef<Path>, mag_limit: f64) -> Result<Self> {
        Self::open_inner(path.as_ref(), mag_limit, None)
    }

    /// Open a partition, yielding only rows whose catalogue (ra, dec) lies
    /// in `selection`. Row groups whose source_id statistics fall outside the
    /// selection (cones padded by [`partitions::DEFAULT_MARGIN_RAD`]) are
    /// skipped without decoding.
    pub fn open_selection(
        path: impl AsRef<Path>,
        mag_limit: f64,
        selection: &SkySelection,
    ) -> Result<Self> {
        Self::open_inner(path.as_ref(), mag_limit, Some(selection))
    }

    fn open_inner(path: &Path, mag_limit: f64, selection: Option<&SkySelection>) -> Result<Self> {
        if mag_limit.is_nan() {
            return Err(error("magnitude limit is NaN"));
        }
        let mut builder =
            ParquetRecordBatchReaderBuilder::try_new(File::open(path)?).map_err(error)?;
        if let Some(selection) = selection {
            let coverage = selection.depth29_coverage(partitions::DEFAULT_MARGIN_RAD)?;
            let groups = row_groups_in(builder.metadata(), &coverage)?;
            builder = builder.with_row_groups(groups);
        }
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
            selection: selection.cloned(),
        })
    }
}

/// Row groups whose source_id min/max may hold a source in `coverage`.
/// Row groups without usable statistics are kept.
fn row_groups_in(
    metadata: &parquet::file::metadata::ParquetMetaData,
    coverage: &[Range<u64>],
) -> Result<Vec<usize>> {
    let column = metadata
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .position(|c| c.path().string() == "source_id")
        .ok_or_else(|| error("missing source_id"))?;
    Ok((0..metadata.num_row_groups())
        .filter(|&i| {
            let Some(parquet::file::statistics::Statistics::Int64(s)) =
                metadata.row_group(i).column(column).statistics()
            else {
                return true;
            };
            let (Some(&lo), Some(&hi)) = (s.min_opt(), s.max_opt()) else {
                return true;
            };
            let (Ok(lo), Ok(hi)) = (u64::try_from(lo), u64::try_from(hi)) else {
                return true;
            };
            let shift = 2 * u32::from(partitions::MAX_DEPTH - partitions::SOURCE_ID_DEPTH);
            let range = (partitions::source_id_healpix12(lo) << shift)
                ..((partitions::source_id_healpix12(hi) + 1) << shift);
            partitions::intersects(coverage, &range)
        })
        .collect())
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
            if let Some(selection) = &self.selection {
                let position = required(batch, "ra", row)
                    .and_then(|ra| Ok((ra, required(batch, "dec", row)?)));
                match position {
                    Ok((ra, dec)) if selection.contains_radec_deg(ra, dec) => {}
                    Ok(_) => continue,
                    Err(e) => return Some(Err(e)),
                }
            }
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
fn int(b: &RecordBatch, name: &str, row: usize) -> Result<Option<i64>> {
    let a = column(b, name)?;
    if a.is_null(row) {
        return Ok(None);
    }
    if let Some(a) = a.as_any().downcast_ref::<Int32Array>() {
        return Ok(Some(a.value(row).into()));
    }
    if let Some(a) = a.as_any().downcast_ref::<Int64Array>() {
        return Ok(Some(a.value(row)));
    }
    Err(error(format!("{name} must be an integer column")))
}
fn count(b: &RecordBatch, name: &str, row: usize) -> Result<Option<u32>> {
    int(b, name, row)?
        .map(|n| u32::try_from(n).map_err(|e| error(format!("{name}: {e}"))))
        .transpose()
}
fn float32(b: &RecordBatch, name: &str, row: usize) -> Result<Option<f32>> {
    Ok(number(b, name, row)?.map(|n| n as f32))
}
fn string<'a>(b: &'a RecordBatch, name: &str, row: usize) -> Result<Option<&'a str>> {
    let a = column(b, name)?
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| error(format!("{name} must be a string")))?;
    Ok((!a.is_null(row)).then(|| a.value(row)))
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
            random_index: int(b, "random_index", row)?
                .map(|n| u64::try_from(n).map_err(|e| error(format!("random_index: {e}"))))
                .transpose()?,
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
            // Null coordinates stay NaN, as GaiaCore stores them unwrapped.
            l: number(b, "l", row)?.unwrap_or(f64::NAN),
            b: number(b, "b", row)?.unwrap_or(f64::NAN),
            ecl_lon: number(b, "ecl_lon", row)?.unwrap_or(f64::NAN),
            ecl_lat: number(b, "ecl_lat", row)?.unwrap_or(f64::NAN),
            phot_g_mean_flux: number(b, "phot_g_mean_flux", row)?,
            phot_g_mean_flux_error: number(b, "phot_g_mean_flux_error", row)?,
            phot_g_n_obs: count(b, "phot_g_n_obs", row)?,
            phot_variable_flag: string(b, "phot_variable_flag", row)?
                .map(VarFlag::parse)
                .unwrap_or_default(),
            astrometric_n_obs_al: count(b, "astrometric_n_obs_al", row)?,
            astrometric_excess_noise: number(b, "astrometric_excess_noise", row)?,
            astrometric_primary_flag: boolean(b, "astrometric_primary_flag", row)?,
            // Not published in DR4.
            astrometric_excess_noise_sig: None,
            duplicated_source: None,
            matched_observations: None,
        },
        radial_velocity: number(b, "radial_velocity", row)?,
        ruwe: number(b, "ruwe", row)?.map(|n| n as f32),
        astrometry_origin: a.value(row).to_owned(),
        winning_source_id_astro: id(b, "winning_source_id_astro", row)?,
        unreliable_astrometry: boolean(b, "unreliable_astrometry", row)?,
        unreliable_g_photometry: boolean(b, "unreliable_g_photometry", row)?,
        astrometric_params: count(b, "astrometric_params", row)?,
        pseudocolour: float32(b, "pseudocolour", row)?,
        pseudocolour_error: float32(b, "pseudocolour_error", row)?,
        correlations: Dr4Correlations {
            ra_dec: float32(b, "ra_dec_corr", row)?,
            ra_parallax: float32(b, "ra_parallax_corr", row)?,
            ra_pmra: float32(b, "ra_pmra_corr", row)?,
            ra_pmdec: float32(b, "ra_pmdec_corr", row)?,
            dec_parallax: float32(b, "dec_parallax_corr", row)?,
            dec_pmra: float32(b, "dec_pmra_corr", row)?,
            dec_pmdec: float32(b, "dec_pmdec_corr", row)?,
            parallax_pmra: float32(b, "parallax_pmra_corr", row)?,
            parallax_pmdec: float32(b, "parallax_pmdec_corr", row)?,
            pmra_pmdec: float32(b, "pmra_pmdec_corr", row)?,
            ra_pseudocolour: float32(b, "ra_pseudocolour_corr", row)?,
            dec_pseudocolour: float32(b, "dec_pseudocolour_corr", row)?,
            parallax_pseudocolour: float32(b, "parallax_pseudocolour_corr", row)?,
            pmra_pseudocolour: float32(b, "pmra_pseudocolour_corr", row)?,
            pmdec_pseudocolour: float32(b, "pmdec_pseudocolour_corr", row)?,
        },
        tentative_parallax_bias: number(b, "tentative_parallax_bias", row)?,
        nu_eff_used_in_astrometry: float32(b, "nu_eff_used_in_astrometry", row)?,
        rv_used_in_astrometry: float32(b, "rv_used_in_astrometry", row)?,
        bp_rp: bp_rp(b, row)?,
        quality: Dr4Quality {
            astrometric_sigma5d_max: float32(b, "astrometric_sigma5d_max", row)?,
            visibility_periods_used: count(b, "visibility_periods_used", row)?,
            ipd_frac_multi_peak: count(b, "ipd_frac_multi_peak", row)?,
            ipd_gof_harmonic_amplitude: float32(b, "ipd_gof_harmonic_amplitude", row)?,
            blended: int(b, "blended", row)?
                .map(|n| i32::try_from(n).map_err(|e| error(format!("blended: {e}"))))
                .transpose()?,
            astrometric_gof_al: float32(b, "astrometric_gof_al", row)?,
        },
    })
}
fn bp_rp(b: &RecordBatch, row: usize) -> Result<Option<BpRpPhotometry>> {
    let bp = number(b, "phot_bp_mean_mag", row)?;
    let rp = number(b, "phot_rp_mean_mag", row)?;
    if bp.is_none() && rp.is_none() {
        return Ok(None);
    }
    Ok(Some(BpRpPhotometry {
        phot_bp_mean_mag: bp,
        phot_bp_mean_flux: number(b, "phot_bp_mean_flux", row)?,
        phot_bp_mean_flux_error: number(b, "phot_bp_mean_flux_error", row)?,
        phot_bp_n_obs: count(b, "phot_bp_n_obs", row)?,
        phot_rp_mean_mag: rp,
        phot_rp_mean_flux: number(b, "phot_rp_mean_flux", row)?,
        phot_rp_mean_flux_error: number(b, "phot_rp_mean_flux_error", row)?,
        phot_rp_n_obs: count(b, "phot_rp_n_obs", row)?,
        bp_rp: float32(b, "bp_rp", row)?,
        ..Default::default()
    }))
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

    /// Every loaded column, keyed by its DR4 name, widened to f64.
    fn loaded(e: &Dr4Entry) -> Vec<(&'static str, Option<f64>)> {
        let c = &e.core;
        let k = &e.correlations;
        let q = &e.quality;
        let p = e.bp_rp.clone().unwrap_or_default();
        let f = |v: Option<f32>| v.map(f64::from);
        let u = |v: Option<u32>| v.map(f64::from);
        vec![
            ("random_index", c.random_index.map(|n| n as f64)),
            ("l", Some(c.l)),
            ("b", Some(c.b)),
            ("ecl_lon", Some(c.ecl_lon)),
            ("ecl_lat", Some(c.ecl_lat)),
            ("phot_g_mean_flux", c.phot_g_mean_flux),
            ("phot_g_mean_flux_error", c.phot_g_mean_flux_error),
            ("phot_g_n_obs", u(c.phot_g_n_obs)),
            ("astrometric_n_obs_al", u(c.astrometric_n_obs_al)),
            ("astrometric_excess_noise", c.astrometric_excess_noise),
            ("astrometric_params", u(e.astrometric_params)),
            ("pseudocolour", f(e.pseudocolour)),
            ("pseudocolour_error", f(e.pseudocolour_error)),
            ("tentative_parallax_bias", e.tentative_parallax_bias),
            ("nu_eff_used_in_astrometry", f(e.nu_eff_used_in_astrometry)),
            ("rv_used_in_astrometry", f(e.rv_used_in_astrometry)),
            ("ra_dec_corr", f(k.ra_dec)),
            ("ra_parallax_corr", f(k.ra_parallax)),
            ("ra_pmra_corr", f(k.ra_pmra)),
            ("ra_pmdec_corr", f(k.ra_pmdec)),
            ("dec_parallax_corr", f(k.dec_parallax)),
            ("dec_pmra_corr", f(k.dec_pmra)),
            ("dec_pmdec_corr", f(k.dec_pmdec)),
            ("parallax_pmra_corr", f(k.parallax_pmra)),
            ("parallax_pmdec_corr", f(k.parallax_pmdec)),
            ("pmra_pmdec_corr", f(k.pmra_pmdec)),
            ("ra_pseudocolour_corr", f(k.ra_pseudocolour)),
            ("dec_pseudocolour_corr", f(k.dec_pseudocolour)),
            ("parallax_pseudocolour_corr", f(k.parallax_pseudocolour)),
            ("pmra_pseudocolour_corr", f(k.pmra_pseudocolour)),
            ("pmdec_pseudocolour_corr", f(k.pmdec_pseudocolour)),
            ("phot_bp_mean_mag", p.phot_bp_mean_mag),
            ("phot_bp_mean_flux", p.phot_bp_mean_flux),
            ("phot_bp_mean_flux_error", p.phot_bp_mean_flux_error),
            ("phot_bp_n_obs", u(p.phot_bp_n_obs)),
            ("phot_rp_mean_mag", p.phot_rp_mean_mag),
            ("phot_rp_mean_flux", p.phot_rp_mean_flux),
            ("phot_rp_mean_flux_error", p.phot_rp_mean_flux_error),
            ("phot_rp_n_obs", u(p.phot_rp_n_obs)),
            ("bp_rp", f(p.bp_rp)),
            ("astrometric_sigma5d_max", f(q.astrometric_sigma5d_max)),
            ("visibility_periods_used", u(q.visibility_periods_used)),
            ("ipd_frac_multi_peak", u(q.ipd_frac_multi_peak)),
            (
                "ipd_gof_harmonic_amplitude",
                f(q.ipd_gof_harmonic_amplitude),
            ),
            ("blended", q.blended.map(f64::from)),
            ("astrometric_gof_al", f(q.astrometric_gof_al)),
        ]
    }

    fn close(actual: f64, expected: f64) -> bool {
        actual == expected || (actual - expected).abs() <= 1e-14 * expected.abs()
    }

    /// Expected values come from PyArrow via data/gaia/dr4/expected_columns.py.
    #[test]
    fn loaded_columns_match_pyarrow() {
        let expected: serde_json::Value = serde_json::from_str(include_str!(
            "../../../data/gaia/dr4/thumbnail-eight-expected.json"
        ))
        .unwrap();
        let rows = Dr4Reader::open(fixture(), f64::INFINITY)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        let expected_rows = expected["rows"].as_array().unwrap();
        assert_eq!(expected_rows.len(), 3);
        for want in expected_rows {
            let e = &rows[want["row"].as_u64().unwrap() as usize];
            assert_eq!(e.core.source_id, want["source_id"].as_u64().unwrap());
            let cols = want["columns"].as_object().unwrap();
            let fields = loaded(e);
            for (name, got) in &fields {
                let w = &cols[*name];
                match (got, w.as_f64()) {
                    (None, None) => assert!(w.is_null(), "{name}"),
                    (Some(g), Some(w)) => assert!(close(*g, w), "{name}: {g} != {w}"),
                    _ => panic!("{name}: {got:?} != {w}"),
                }
            }
            // The booleans, the variability string and the 5x5 matrix.
            let checked = fields.len() + 2;
            assert_eq!(checked, cols.len(), "every expected column is compared");
            assert_eq!(
                e.core.astrometric_primary_flag,
                cols["astrometric_primary_flag"].as_bool()
            );
            assert_eq!(
                e.core.phot_variable_flag,
                VarFlag::parse(cols["phot_variable_flag"].as_str().unwrap())
            );
            let cov = e.covariance_5x5().unwrap();
            let want_cov = want["covariance_5x5"].as_array().unwrap();
            for i in 0..5 {
                for j in 0..5 {
                    let w = want_cov[i][j].as_f64().unwrap();
                    assert!(close(cov[i][j], w), "cov[{i}][{j}] {} != {w}", cov[i][j]);
                }
            }
            assert_eq!(e.core.astrometric_excess_noise_sig, None);
            assert_eq!(e.core.duplicated_source, None);
            assert_eq!(e.core.matched_observations, None);
            let p = e.bp_rp.as_ref().unwrap();
            assert_eq!((p.bp_g, p.g_rp, p.phot_proc_mode), (None, None, None));
        }
        assert_eq!(rows[0].core.phot_variable_flag, VarFlag::NotVariable);
        assert_eq!(rows[1].core.phot_variable_flag, VarFlag::NotAvailable);
        assert_eq!(rows[5].astrometric_params, Some(31));
        assert_eq!(rows[5].pseudocolour, None);
    }

    #[test]
    fn covariance_hand_computed_entry() {
        // Row 5 (5-parameter solution), values read by PyArrow:
        // ra_error 0.026328526437282562 mas, dec_error 0.019435469061136246 mas,
        // ra_dec_corr 0.2847001850605011, parallax_error 0.029728583991527557 mas,
        // pmra_error 0.016711315140128136, pmdec_error 0.011085630394518375 mas/yr,
        // pmra_pmdec_corr 0.2394835203886032. Products computed in Python.
        let rows = Dr4Reader::open(fixture(), f64::INFINITY)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        let e = &rows[5];
        let cov = e.covariance_5x5().unwrap();
        assert!(close(cov[0][1], 0.00014568315190268018));
        assert_eq!(cov[1][0], cov[0][1]);
        assert!(close(cov[2][2], 0.0008837887061413086));
        assert!(close(cov[3][4], 4.4365630462382014e-05));
        assert_eq!(cov[4][3], cov[3][4]);
        let mut two_param = e.clone();
        two_param.core.parallax_error = None;
        assert!(two_param.covariance_5x5().is_none());
        let mut no_corr = e.clone();
        no_corr.correlations.pmra_pmdec = None;
        assert!(no_corr.covariance_5x5().is_none());
    }

    #[test]
    fn selection_filters_rows_and_row_groups() {
        let all = Dr4Reader::open(fixture(), f64::INFINITY)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        let near = SkySelection::cone(all[3].core.ra, all[3].core.dec, 0.01);
        let rows = Dr4Reader::open_selection(fixture(), f64::INFINITY, &near)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].core.source_id, all[3].core.source_id);
        // Every fixture row lies within 8 degrees of (44, 10).
        let wide = SkySelection::cone(44.0, 10.0, 8.0);
        let rows = Dr4Reader::open_selection(fixture(), f64::INFINITY, &wide).unwrap();
        assert_eq!(rows.count(), 8);
        // A cone on the far side of the sky prunes the only row group.
        let far = SkySelection::cone(225.0, -40.0, 1.0);
        let file = File::open(fixture()).unwrap();
        let builder = ParquetRecordBatchReaderBuilder::try_new(file).unwrap();
        let coverage = far
            .depth29_coverage(partitions::DEFAULT_MARGIN_RAD)
            .unwrap();
        assert!(row_groups_in(builder.metadata(), &coverage)
            .unwrap()
            .is_empty());
        let near_coverage = near.depth29_coverage(0.0).unwrap();
        assert_eq!(
            row_groups_in(builder.metadata(), &near_coverage).unwrap(),
            vec![0]
        );
        let rows = Dr4Reader::open_selection(fixture(), f64::INFINITY, &far).unwrap();
        assert_eq!(rows.count(), 0);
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
        assert!(artifact("_data_file_sizes.txt").is_ok());
        let b = artifact("data/region=B332/sector_001/GaiaSource_B332_001_002.parquet").unwrap();
        assert_eq!(
            b.key.as_str(),
            "gaia/dr4/gaia_source/data/region-B332/sector_001/GaiaSource_B332_001_002.parquet"
        );
        assert!(Dr4Reader::open(fixture(), f64::NAN).is_err());
    }
}
