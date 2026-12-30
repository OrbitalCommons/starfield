//! Starfield: Rust astronomical calculations library inspired by Python's skyfield
//!
//! This crate provides high-precision astronomical calculations for positions
//! of stars, planets, and other celestial objects.

use crate::catalogs::StarCatalog;
use std::path::Path;
use thiserror::Error;

pub mod almanac;
#[cfg(feature = "analytic")]
pub mod analyticlib;
pub mod catalogs;
pub mod celestial;
pub mod constants;
pub mod constellationlib;
pub mod coordinates;
pub mod data;
pub mod earthlib;
pub mod eclipselib;
pub mod elementslib;
pub mod errors;
pub mod framelib;
#[cfg(feature = "image")]
pub mod image;
pub mod jplephem;
pub mod jplephem_ext;
pub mod keplerlib;
pub mod magnitudelib;
pub mod nbodylib;
pub mod nutationlib;
pub mod planetarylib;
pub mod planetlib;
pub mod positions;
pub mod precessionlib;
#[cfg(feature = "python-tests")]
pub mod pybridge;
pub mod relativity;
pub mod searchlib;
pub mod secularlib;
pub mod sgp4lib;
pub mod starlib;
pub mod statslib;
pub mod surveylib;
pub mod time;
pub mod toposlib;
#[cfg(feature = "units")]
pub mod units;

// Re-export commonly used types
pub use coordinates::{Equatorial, ProperMotion};
pub use time::{CalendarTuple, Time, Timescale};

/// Main error type for the starfield library
#[derive(Debug, Error)]
pub enum StarfieldError {
    #[error("Time error: {0}")]
    TimeError(String),

    #[error("Data error: {0}")]
    DataError(String),

    #[error("Calculation error: {0}")]
    CalculationError(String),

    #[error("I/O error: {0}")]
    IoError(#[from] std::io::Error),

    #[error("Object not found: {0}")]
    ObjectNotFound(String),

    #[error("Position does not carry the observer's barycentric position")]
    MissingObserver,

    #[error("Ephemeris error: {0}")]
    EphemerisError(#[from] jplephem::JplephemError),

    /// A data file could not be resolved through the pull-through cache.
    #[cfg(feature = "datastore")]
    #[error("Datastore error: {0}")]
    Datastore(#[from] starfield_datastore::DatastoreError),
}

/// Result type for starfield operations
pub type Result<T> = std::result::Result<T, StarfieldError>;

/// Entry point for loading standard astronomical data
pub struct Loader {
    data_dir: Option<std::path::PathBuf>,
}

impl Loader {
    /// Create a new loader with default data directory
    pub fn new() -> Self {
        Self { data_dir: None }
    }

    /// Set a custom data directory.
    ///
    /// With the `datastore` feature the directory becomes the root of a
    /// content-addressed cache; a flat file already there under its plain
    /// name (`de421.bsp`) is adopted on first use rather than re-downloaded.
    pub fn with_data_dir<P: AsRef<Path>>(mut self, path: P) -> Self {
        self.data_dir = Some(path.as_ref().to_path_buf());
        self
    }

    /// Load the Hipparcos star catalog with a specified magnitude limit
    pub fn load_hipparcos_catalog(
        &self,
        magnitude_limit: f64,
    ) -> Result<catalogs::HipparcosCatalog> {
        use crate::data::download_hipparcos;

        // Download/cache the Hipparcos catalog
        let dat_path = download_hipparcos()?;

        // Load the catalog
        catalogs::HipparcosCatalog::from_dat_file(dat_path, magnitude_limit)
    }

    /// Load the Gaia star catalog from a specific file (CSV or gzipped CSV) with a magnitude limit
    pub fn load_gaia_catalog_from_file<P: AsRef<Path>>(
        &self,
        path: P,
        magnitude_limit: f64,
    ) -> Result<catalogs::GaiaCatalog> {
        // Load the catalog from the provided file
        catalogs::GaiaCatalog::from_file(path, magnitude_limit)
    }

    /// Load the Gaia star catalog from all cached files (CSV or gzipped CSV) with a magnitude limit
    pub fn load_gaia_catalog(&self, magnitude_limit: f64) -> Result<catalogs::GaiaCatalog> {
        use crate::data::list_cached_gaia_files;

        // Get list of all cached Gaia files
        let files = list_cached_gaia_files()?;

        if files.is_empty() {
            return Err(StarfieldError::DataError(
                "No Gaia catalog files found in cache. Use the gaia_downloader tool to download them.".to_string()
            ));
        }

        println!("Loading Gaia catalog from {} cached files...", files.len());

        // Load the first file to initialize the catalog
        let mut catalog = self.load_gaia_catalog_from_file(&files[0], magnitude_limit)?;

        // Load the rest of the files and merge them into the catalog
        for file in files.iter().skip(1) {
            println!("Loading additional file: {}", file.display());
            let additional_catalog = self.load_gaia_catalog_from_file(file, magnitude_limit)?;
            catalog.merge(additional_catalog)?;
        }

        println!(
            "Successfully loaded Gaia catalog with {} stars",
            catalog.len()
        );
        Ok(catalog)
    }

    /// Load the Gaia catalog in synthetic mode (for testing or when real data is unavailable)
    #[cfg(feature = "random")]
    pub fn load_synthetic_gaia_catalog(&self) -> catalogs::GaiaCatalog {
        catalogs::GaiaCatalog::create_synthetic()
    }

    /// Load a SPICE SPK/BSP ephemeris file from a local path.
    ///
    /// Returns a SpiceKernel that can compute planetary positions.
    pub fn load_spk<P: AsRef<Path>>(&self, path: P) -> Result<jplephem::SpiceKernel> {
        Ok(jplephem::SpiceKernel::open(path)?)
    }

    /// Load planetary ephemeris from a local BSP file path.
    pub fn load_ephemeris<P: AsRef<Path>>(&self, path: P) -> Result<planetlib::Ephemeris> {
        let kernel = jplephem::SpiceKernel::open(path)?;
        Ok(planetlib::Ephemeris::from_kernel(kernel))
    }

    /// Open a data file by name, automatically downloading it if necessary.
    ///
    /// Recognizes `.bsp` ephemeris filenames (e.g. `"de421.bsp"`, `"de430t.bsp"`)
    /// and downloads them from JPL/NAIF servers to the cache directory.
    /// Files are cached in `data_dir` (if set) or `~/.cache/starfield/`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// let loader = starfield_core::Loader::new();
    /// let mut kernel = loader.open("de421.bsp").unwrap();
    /// ```
    pub fn open(&self, filename: &str) -> Result<jplephem::SpiceKernel> {
        let path = data::download_or_cache(filename, self.data_dir.as_deref())?;
        Ok(jplephem::SpiceKernel::open(path)?)
    }

    /// Resolve several named SPK files through the datastore and combine them.
    ///
    /// Names are loaded in order: later files override overlapping segments
    /// for the same center/target pair. See [`jplephem::SpiceKernel::open_many`].
    ///
    /// ```no_run
    /// let loader = starfield_core::Loader::new();
    /// let kernel = loader.open_many(&["de440s.bsp", "mar099.bsp", "jup365.bsp"])?;
    /// # Ok::<(), starfield_core::StarfieldError>(())
    /// ```
    pub fn open_many(&self, filenames: &[&str]) -> Result<jplephem::SpiceKernel> {
        let paths = filenames
            .iter()
            .map(|filename| data::download_or_cache(filename, self.data_dir.as_deref()))
            .collect::<Result<Vec<_>>>()?;
        Ok(jplephem::SpiceKernel::open_many(&paths)?)
    }

    /// Open a planetary SPK merged with the default satellite kernel of
    /// each listed planetary system.
    ///
    /// `systems` are system barycentre NAIF IDs, `4` (Mars) through `9`
    /// (Pluto); each maps to a kernel through
    /// [`jplephem::default_satellite_kernel`]. The planetary kernel loads
    /// first and the satellite kernels follow in the order given, as with
    /// [`Self::open_many`]. Fails before resolving any file if a system has
    /// no default satellite kernel.
    ///
    /// ```no_run
    /// use starfield_core::jplephem::names::targets;
    ///
    /// let loader = starfield_core::Loader::new();
    /// let kernel = loader.open_with_satellites(
    ///     "de440s.bsp",
    ///     &[targets::JUPITER_BARYCENTER, targets::SATURN_BARYCENTER],
    /// )?;
    /// # Ok::<(), starfield_core::StarfieldError>(())
    /// ```
    pub fn open_with_satellites(
        &self,
        planetary: &str,
        systems: &[i32],
    ) -> Result<jplephem::SpiceKernel> {
        let mut filenames = Vec::with_capacity(systems.len() + 1);
        filenames.push(planetary);
        for &system in systems {
            let name = jplephem::default_satellite_kernel(system).ok_or_else(|| {
                StarfieldError::DataError(format!(
                    "no default satellite kernel for NAIF ID {system}; \
                     expected a planetary system barycentre 4-9"
                ))
            })?;
            filenames.push(name);
        }
        self.open_many(&filenames)
    }

    /// Open a BSP file and return an Ephemeris, downloading if necessary.
    ///
    /// # Example
    ///
    /// ```no_run
    /// let loader = starfield_core::Loader::new();
    /// let eph = loader.open_ephemeris("de421.bsp").unwrap();
    /// ```
    pub fn open_ephemeris(&self, filename: &str) -> Result<planetlib::Ephemeris> {
        let kernel = self.open(filename)?;
        Ok(planetlib::Ephemeris::from_kernel(kernel))
    }

    /// Open a NAIF text kernel and return the constants it assigns.
    ///
    /// Text kernels are the plain-text `.tpc` and `.tf` files, such as
    /// `pck00011.tpc`. The file is looked up in `data_dir` (if set) or in
    /// `~/.cache/starfield/`.
    ///
    /// The embedded IAU table covers the Sun, eight planets, Moon and Pluto.
    /// Loading `pck00011.tpc` adds its satellite radii and rotational elements;
    /// use numeric NAIF IDs with `radii()` and `frame_for()`. Constants that
    /// the file does not supply still return `None` or an error.
    ///
    /// With the datastore feature, an uncached file needs a configured mirror
    /// or `STARFIELD_ALLOW_UPSTREAM=1` to permit downloading from NAIF, just
    /// like [`Self::open`]. Text and binary PCKs use the same cache policy.
    ///
    /// # Example
    ///
    /// ```no_run
    /// let loader = starfield_core::Loader::new();
    /// let pc = loader.open_text_pck("pck00011.tpc").unwrap();
    /// assert_eq!(pc.radii(499), Some([3396.19, 3396.19, 3376.20]));
    /// ```
    pub fn open_text_pck(&self, filename: &str) -> Result<planetarylib::PlanetaryConstants> {
        let path = data::download_or_cache(filename, self.data_dir.as_deref())?;
        let mut constants = planetarylib::PlanetaryConstants::new();
        constants.open_text(path)?;
        Ok(constants)
    }

    /// Open a binary PCK kernel, downloading it if necessary.
    ///
    /// Binary PCK kernels are the `.bpc` files that hold the orientation of a
    /// body-fixed frame, such as `moon_pa_de421_1900-2050.bpc`. The file is
    /// looked up in `data_dir` (if set) or in `~/.cache/starfield/`, and
    /// downloaded from NAIF when it is not there.
    ///
    /// Hand the result to
    /// [`PlanetaryConstants::read_binary`](planetarylib::PlanetaryConstants::read_binary)
    /// to build frames from it.
    ///
    /// With the datastore feature, an uncached file needs a configured mirror
    /// or `STARFIELD_ALLOW_UPSTREAM=1` to permit downloading from NAIF, just
    /// like [`Self::open`]. Text and binary PCKs use the same cache policy.
    ///
    /// # Example
    ///
    /// ```no_run
    /// let loader = starfield_core::Loader::new();
    /// let pck = loader.open_binary_pck("moon_pa_de421_1900-2050.bpc").unwrap();
    /// assert!(pck.segment_for(31006).is_some());
    /// ```
    pub fn open_binary_pck(&self, filename: &str) -> Result<jplephem::pck::PCK> {
        let path = data::download_or_cache(filename, self.data_dir.as_deref())?;
        Ok(jplephem::pck::PCK::open(path)?)
    }

    /// Ensure a data file is available locally, downloading if needed.
    ///
    /// Returns the local path without opening or parsing the file.
    pub fn ensure_file(&self, filename: &str) -> Result<std::path::PathBuf> {
        data::download_or_cache(filename, self.data_dir.as_deref())
    }

    /// Load a timescale for time conversions
    pub fn timescale(&self) -> time::Timescale {
        time::Timescale::default()
    }
}

/// A central object representing the solar system
pub struct Starfield {
    // Implementation would mirror skyfield's Skyfield class
}

impl Default for Loader {
    fn default() -> Self {
        Self::new()
    }
}

// Re-export CelestialObject trait from celestial module
pub use celestial::CelestialObject;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalogs::StarCatalog;

    // Skip this test in CI as it requires downloading data
    #[test]
    #[ignore]
    fn test_synthetic_hip_catalog() {
        // This test uses our synthetic catalog data that mimics Hipparcos format

        // Create a loader
        let loader = Loader::new();

        // Load the synthetic Hipparcos catalog with magnitude 6.0 (naked eye visibility)
        let catalog = loader
            .load_hipparcos_catalog(6.0)
            .expect("Failed to load synthetic catalog");

        // Print the number of stars
        let star_count = catalog.len();
        println!(
            "Loaded {} stars from synthetic Hipparcos catalog",
            star_count
        );

        // Verify we have a reasonable number of stars (should be around 5000)
        assert!(star_count > 1000, "Too few stars loaded: {}", star_count);

        // Check for some well-known bright stars we explicitly added to the synthetic data
        let sirius = catalog.get_star(32349); // Sirius
        assert!(sirius.is_some(), "Sirius not found in catalog");
        println!("Found Sirius: {:?}", sirius.unwrap());

        let vega = catalog.get_star(91262); // Vega
        assert!(vega.is_some(), "Vega not found in catalog");

        // Verify magnitude filtering works
        let bright_stars = catalog.brighter_than(1.0);
        println!("Stars brighter than magnitude 1.0: {}", bright_stars.len());
        assert!(!bright_stars.is_empty(), "No bright stars found");

        // Test filtering by sky region (Orion's belt)
        let orion_belt_stars = catalog.filter(|star| {
            (star.ra >= 80.0 && star.ra <= 85.0) && (star.dec >= -2.0 && star.dec <= 0.0)
        });

        println!(
            "Found {} stars in Orion's belt region",
            orion_belt_stars.len()
        );
        assert!(
            !orion_belt_stars.is_empty(),
            "No stars found in Orion's belt region"
        );
    }

    #[test]
    fn open_with_satellites_rejects_systems_without_a_default_kernel() {
        let dir = tempfile::tempdir().unwrap();
        let loader = Loader::new().with_data_dir(dir.path());
        for system in [3, 499, 10] {
            let Err(err) = loader.open_with_satellites("de440s.bsp", &[5, system]) else {
                panic!("system {system} opened");
            };
            assert!(
                matches!(&err, StarfieldError::DataError(msg) if msg.contains(&format!("NAIF ID {system};"))),
                "unexpected error for {system}: {err}"
            );
        }
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn test_synthetic_hipparcos() {
        // Instead of downloading the catalog, we'll use a synthetic one for testing
        use crate::catalogs::hipparcos::HipparcosCatalog;

        // Create a synthetic catalog
        let catalog = HipparcosCatalog::create_synthetic();

        // Print the number of stars
        let star_count = catalog.len();
        println!("Loaded {} stars from Hipparcos catalog", star_count);

        // Verify we have a reasonable number of stars
        // The Hipparcos catalog has about 118,000 stars total, but we're limiting by magnitude
        assert!(star_count > 1000, "Too few stars loaded: {}", star_count);

        // Verify some bright stars are present
        // Sirius (HIP 32349) - The brightest star in the night sky
        let sirius = catalog.get_star(32349);
        assert!(sirius.is_some(), "Sirius not found in catalog");

        // Vega (HIP 91262)
        let vega = catalog.get_star(91262);
        assert!(vega.is_some(), "Vega not found in catalog");

        // Test magnitude filtering
        let bright_stars = catalog.brighter_than(1.0);
        println!("Stars brighter than magnitude 1.0: {}", bright_stars.len());
        assert!(!bright_stars.is_empty(), "No bright stars found");
    }
}
