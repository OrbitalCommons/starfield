//! Downloader module for retrieving astronomical data
//!
//! This module handles downloading and caching of astronomical data files.

use std::env;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
#[cfg(all(
    not(feature = "datastore"),
    feature = "download",
    not(target_arch = "wasm32")
))]
use std::time::Duration;

use crate::Result;
use crate::StarfieldError;

#[cfg(all(
    not(feature = "datastore"),
    feature = "download",
    not(target_arch = "wasm32")
))]
use indicatif::{ProgressBar, ProgressStyle};

/// The Hipparcos main catalogue as served by CDS.
pub const HIPPARCOS_URL: &str = "https://cdsarc.cds.unistra.fr/ftp/cats/I/239/hip_main.dat";

/// Base URL for JPL planetary ephemeris BSP files
pub const JPL_BSP_URL: &str = "https://ssd.jpl.nasa.gov/ftp/eph/planets/bsp/";

/// Base URL for NAIF satellite SPK files
pub const NAIF_SATELLITES_URL: &str =
    "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/satellites/";

/// Base URL for NAIF generic PCK kernels
///
/// Holds both the text kernels (`.tpc`, e.g. `pck00011.tpc`, which carries the
/// IAU/WGCCRE radii and rotational elements) and the binary kernels (`.bpc`,
/// e.g. `moon_pa_de440_200625.bpc` and `earth_latest_high_prec.bpc`).
pub const NAIF_PCK_URL: &str = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/";

/// Base URL for NAIF satellite frame kernels
///
/// Holds the text frame kernels (`.tf`) that name the body-fixed frames a
/// binary PCK orients, such as `moon_080317.tf`, which defines
/// `MOON_PA_DE421` and `MOON_ME`.
pub const NAIF_FK_SATELLITES_URL: &str =
    "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/fk/satellites/";

/// Base URL for NAIF leap-second kernels (`.tls`, e.g. `naif0012.tls`).
pub const NAIF_LSK_URL: &str = "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/lsk/";

/// NAIF's own copy of the planetary SPKs (`de440.bsp`), the same files JPL
/// serves from [`JPL_BSP_URL`]; older releases sit under `a_old_versions/`.
pub const NAIF_PLANETS_URL: &str =
    "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/";

/// Superseded planetary SPKs on NAIF (`de421.bsp`, `de405.bsp`).
pub const NAIF_PLANETS_OLD_URL: &str =
    "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/planets/a_old_versions/";

/// Get the cache directory path
pub fn get_cache_dir() -> PathBuf {
    let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".cache").join("starfield")
}

/// Ensure that the cache directory exists
pub fn ensure_cache_dir() -> io::Result<PathBuf> {
    let cache_dir = get_cache_dir();
    fs::create_dir_all(&cache_dir)?;
    Ok(cache_dir)
}

/// Check if a file exists and is not empty
#[cfg(not(feature = "datastore"))]
pub(crate) fn file_exists_and_not_empty<P: AsRef<Path>>(path: P) -> bool {
    match fs::metadata(path) {
        Ok(metadata) => metadata.is_file() && metadata.len() > 0,
        Err(_) => false,
    }
}

/// Download a file from URL to a local path
#[cfg(not(feature = "datastore"))]
#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
fn download_file<P: AsRef<Path>>(url: &str, path: P) -> Result<()> {
    // Create parent directories if they don't exist
    if let Some(parent) = path.as_ref().parent() {
        fs::create_dir_all(parent).map_err(StarfieldError::IoError)?;
    }

    // Create a temporary file first to avoid partial downloads
    let temp_path = path.as_ref().with_extension("tmp");
    let mut file = BufWriter::new(File::create(&temp_path).map_err(StarfieldError::IoError)?);

    // Create HTTP client with timeout
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .map_err(|e| StarfieldError::DataError(format!("Failed to create HTTP client: {}", e)))?;

    // Make the request
    let mut response = client
        .get(url)
        .send()
        .map_err(|e| StarfieldError::DataError(format!("Failed to download file: {}", e)))?;

    // Check if the request was successful
    if !response.status().is_success() {
        return Err(StarfieldError::DataError(format!(
            "Failed to download file, status: {}",
            response.status()
        )));
    }

    // Copy the response body to the file
    let mut buffer = [0; 8192];
    loop {
        let bytes_read = response
            .read(&mut buffer)
            .map_err(|e| StarfieldError::DataError(format!("Failed to read response: {}", e)))?;

        if bytes_read == 0 {
            break;
        }

        file.write_all(&buffer[..bytes_read])
            .map_err(StarfieldError::IoError)?;
    }

    // Flush and sync the file
    file.flush().map_err(StarfieldError::IoError)?;
    drop(file);

    // Rename the temporary file to the final path
    fs::rename(temp_path, path).map_err(StarfieldError::IoError)?;

    Ok(())
}

/// Decompress a gzipped file
/// Currently unused as we're using synthetic data, but kept for future reference
#[allow(dead_code)]
fn decompress_gzip<P: AsRef<Path>, Q: AsRef<Path>>(gz_path: P, output_path: Q) -> Result<()> {
    let file = File::open(&gz_path).map_err(StarfieldError::IoError)?;

    // Check if file is a valid gzip file (gzip header starts with magic numbers 0x1F 0x8B)
    let mut header = [0u8; 2];
    {
        let mut file_clone = file.try_clone().map_err(StarfieldError::IoError)?;
        if file_clone.read_exact(&mut header).is_err() || header != [0x1F, 0x8B] {
            return Err(StarfieldError::DataError(format!(
                "Invalid gzip file: {:?} is not a valid gzip header",
                header
            )));
        }
    }

    let gz = BufReader::new(file);
    let mut decoder = flate2::read::GzDecoder::new(gz);

    // Try to validate the gzip file by reading a bit
    let mut test_buffer = [0u8; 1024];
    if decoder.read(&mut test_buffer).is_err() {
        // If we get an error, the file might be corrupted
        // Remove the file and return an error
        let _ = fs::remove_file(&gz_path);
        return Err(StarfieldError::DataError(
            "Downloaded file appears to be corrupt. File removed, please try again.".to_string(),
        ));
    }

    // Reset the decoder and actually decompress
    let file = File::open(gz_path).map_err(StarfieldError::IoError)?;
    let gz = BufReader::new(file);
    let mut decoder = flate2::read::GzDecoder::new(gz);

    let output_file = File::create(&output_path).map_err(StarfieldError::IoError)?;
    let mut writer = BufWriter::new(output_file);

    match io::copy(&mut decoder, &mut writer) {
        Ok(_) => {
            writer.flush().map_err(StarfieldError::IoError)?;
            Ok(())
        }
        Err(e) => {
            // Clean up partial files on error
            let _ = fs::remove_file(&output_path);
            Err(StarfieldError::DataError(format!(
                "Failed to decompress file: {}",
                e
            )))
        }
    }
}

/// Resolve the download URL for a known data filename.
///
/// Returns `Some(full_url)` if the filename matches a known pattern,
/// `None` otherwise. Full URLs (containing `://`) pass through unchanged.
///
/// Recognized patterns:
///
/// - `*.bsp` — SPK ephemerides, from JPL, or from the NAIF satellite
///   directory for Mars, Jupiter, Saturn, Uranus, Neptune and Pluto
/// - `*.tpc`, `*.bpc` — text and binary PCK kernels, from [`NAIF_PCK_URL`]
/// - `*.tf` — text frame kernels, from [`NAIF_FK_SATELLITES_URL`]
/// - `*.tls` — leap-second kernels, from [`NAIF_LSK_URL`]
pub fn resolve_url(filename: &str) -> Option<String> {
    if filename.contains("://") {
        return Some(filename.to_string());
    }

    if filename.ends_with(".bsp") {
        let base = if is_satellite_spk(filename) {
            NAIF_SATELLITES_URL
        } else {
            JPL_BSP_URL
        };
        return Some(format!("{}{}", base, filename));
    }

    if filename.ends_with(".tpc") || filename.ends_with(".bpc") {
        return Some(format!("{}{}", NAIF_PCK_URL, filename));
    }

    if filename.ends_with(".tf") {
        return Some(format!("{}{}", NAIF_FK_SATELLITES_URL, filename));
    }

    if filename.ends_with(".tls") {
        return Some(format!("{}{}", NAIF_LSK_URL, filename));
    }

    None
}

/// Whether a filename follows NAIF's planetary-satellite SPK naming scheme.
pub(crate) fn is_satellite_spk(filename: &str) -> bool {
    filename.ends_with(".bsp")
        && ["mar", "jup", "sat", "ura", "nep", "plu"]
            .iter()
            .any(|prefix| filename.starts_with(prefix))
}

/// Download a file from URL to a local path, showing a progress bar.
///
/// Uses a longer timeout (600s) suitable for large ephemeris files.
/// Downloads to a temporary file first, then atomically renames.
#[cfg(not(feature = "datastore"))]
#[cfg(all(feature = "download", not(target_arch = "wasm32")))]
pub fn download_file_with_progress<P: AsRef<Path>>(url: &str, path: P) -> Result<()> {
    if let Some(parent) = path.as_ref().parent() {
        fs::create_dir_all(parent).map_err(StarfieldError::IoError)?;
    }

    let temp_path = path.as_ref().with_extension("tmp");
    let mut file = BufWriter::new(File::create(&temp_path).map_err(StarfieldError::IoError)?);

    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(600))
        .build()
        .map_err(|e| StarfieldError::DataError(format!("Failed to create HTTP client: {}", e)))?;

    let response = client
        .get(url)
        .send()
        .map_err(|e| StarfieldError::DataError(format!("Failed to download {}: {}", url, e)))?;

    if !response.status().is_success() {
        return Err(StarfieldError::DataError(format!(
            "Download failed for {}: HTTP {}",
            url,
            response.status()
        )));
    }

    let total_size = response.content_length().unwrap_or(0);
    let pb = if total_size > 0 {
        let pb = ProgressBar::new(total_size);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("[{bar:40}] {percent}% {bytes}/{total_bytes} ({bytes_per_sec})")
                .unwrap()
                .progress_chars("##-"),
        );
        Some(pb)
    } else {
        None
    };

    let mut reader = io::BufReader::new(response);
    let mut downloaded: u64 = 0;
    let mut buffer = [0u8; 131_072]; // 128KB chunks

    loop {
        let bytes_read = reader
            .read(&mut buffer)
            .map_err(|e| StarfieldError::DataError(format!("Failed to read response: {}", e)))?;

        if bytes_read == 0 {
            break;
        }

        file.write_all(&buffer[..bytes_read])
            .map_err(StarfieldError::IoError)?;

        downloaded += bytes_read as u64;
        if let Some(ref pb) = pb {
            pb.set_position(downloaded);
        }
    }

    if let Some(ref pb) = pb {
        pb.finish_and_clear();
    }

    file.flush().map_err(StarfieldError::IoError)?;
    drop(file);

    fs::rename(temp_path, path).map_err(StarfieldError::IoError)?;

    Ok(())
}

/// Ensure a data file is available locally, downloading it if necessary.
///
/// With the `datastore` feature the file resolves through the pull-through
/// cache rooted at `data_dir` (or `~/.cache/starfield/`): local disk, then
/// the mirror named by `STARFIELD_MIRROR`, then — only with
/// `STARFIELD_ALLOW_UPSTREAM=1` — the archive. A flat file the previous
/// downloader left under its plain name in that directory is adopted on
/// first use, validated like a download, so nothing is fetched twice. The
/// returned path is content-addressed and stays valid until an explicit
/// `gc`. Use [`crate::data::download_or_cache_with`] to supply the store.
///
/// Without the feature, checks the directory for the file and downloads it
/// directly from the archive if absent.
#[cfg(feature = "datastore")]
pub fn download_or_cache(filename: &str, data_dir: Option<&Path>) -> Result<PathBuf> {
    use super::artifacts::{adopt_legacy_cache_from, artifact_for, store_for};

    let store = store_for(data_dir)?;
    let artifact = artifact_for(filename)?;
    if !filename.contains("://") {
        let legacy_dir = data_dir
            .map(Path::to_path_buf)
            .unwrap_or_else(get_cache_dir);
        adopt_legacy_cache_from(&store, &artifact, &legacy_dir.join(filename));
    }
    Ok(store.get(&artifact)?)
}

/// Ensure a data file is available locally, downloading it if necessary.
///
/// Checks `data_dir` (or the default cache `~/.cache/starfield/`) for the file.
/// If not found, resolves the URL from the filename and downloads it.
/// Returns the path to the local file.
#[cfg(not(feature = "datastore"))]
pub fn download_or_cache(filename: &str, data_dir: Option<&Path>) -> Result<PathBuf> {
    let dir = match data_dir {
        Some(d) => {
            fs::create_dir_all(d).map_err(StarfieldError::IoError)?;
            d.to_path_buf()
        }
        None => ensure_cache_dir().map_err(StarfieldError::IoError)?,
    };

    let local_path = dir.join(filename);

    if file_exists_and_not_empty(&local_path) {
        return Ok(local_path);
    }

    let url = resolve_url(filename).ok_or_else(|| {
        StarfieldError::DataError(format!(
            "Unknown file '{}'. Provide a recognized filename (e.g. de421.bsp) or a full URL.",
            filename
        ))
    })?;

    eprintln!("Downloading {} ...", url);
    download_file_with_progress(&url, &local_path)?;
    eprintln!("Saved to {}", local_path.display());

    Ok(local_path)
}

/// Resolve the Hipparcos catalogue through the pull-through cache.
///
/// A `hip_main.dat` left by the previous downloader in `~/.cache/starfield/`,
/// or one placed in the working directory for CI, is adopted first.
#[cfg(feature = "datastore")]
pub fn download_hipparcos() -> Result<PathBuf> {
    use super::artifacts::{adopt_legacy_cache_from, hipparcos_artifact, store_for};

    let store = store_for(None)?;
    let artifact = hipparcos_artifact();
    let _ = adopt_legacy_cache_from(&store, &artifact, &get_cache_dir().join("hip_main.dat"))
        || adopt_legacy_cache_from(&store, &artifact, Path::new("hip_main.dat"));
    Ok(store.get(&artifact)?)
}

/// Download the Hipparcos catalog
#[cfg(not(feature = "datastore"))]
pub fn download_hipparcos() -> Result<PathBuf> {
    let cache_dir = ensure_cache_dir().map_err(StarfieldError::IoError)?;

    // File paths
    let dat_path = cache_dir.join("hip_main.dat");

    // If the file already exists and is not empty, return its path
    if file_exists_and_not_empty(&dat_path) {
        println!("Using cached Hipparcos catalog from {}", dat_path.display());
        return Ok(dat_path);
    }

    // Check if hip_main.dat exists in the project root (for CI environments)
    let project_root_dat = PathBuf::from("hip_main.dat");
    if file_exists_and_not_empty(&project_root_dat) {
        println!(
            "Using Hipparcos catalog from project root: {}",
            project_root_dat.display()
        );

        // Copy the file to the cache directory
        fs::copy(&project_root_dat, &dat_path).map_err(StarfieldError::IoError)?;
        println!("Copied Hipparcos catalog to cache: {}", dat_path.display());
        return Ok(dat_path);
    }

    // Download the real Hipparcos catalog
    println!("Downloading Hipparcos catalog from {}...", HIPPARCOS_URL);
    println!("This may take a moment as the catalog is approximately 36MB");

    // Attempt to download the file
    match download_file(HIPPARCOS_URL, &dat_path) {
        Ok(_) => {
            println!(
                "Hipparcos catalog downloaded successfully to {}",
                dat_path.display()
            );
            Ok(dat_path)
        }
        Err(e) => {
            // If download fails, we could provide a fallback to synthetic data, but
            // for now we'll just return the error
            println!("Failed to download Hipparcos catalog: {}", e);
            println!("Check your internet connection or try again later.");
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cache_dir() {
        let cache_dir = get_cache_dir();
        assert!(cache_dir.to_str().unwrap().contains(".cache/starfield"));
    }

    #[test]
    fn test_resolve_url_bsp() {
        assert_eq!(
            resolve_url("de421.bsp"),
            Some("https://ssd.jpl.nasa.gov/ftp/eph/planets/bsp/de421.bsp".to_string())
        );
    }

    #[test]
    fn test_resolve_url_jupiter_bsp() {
        assert_eq!(
            resolve_url("jup365.bsp"),
            Some(
                "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/spk/satellites/jup365.bsp"
                    .to_string()
            )
        );
    }

    #[test]
    fn test_resolve_url_other_satellite_systems() {
        for name in [
            "mar099.bsp",
            "sat441.bsp",
            "ura184_part-1.bsp",
            "ura184_part-2.bsp",
            "ura184_part-3.bsp",
            "ura111xl-701.bsp",
            "nep097.bsp",
            "nep105.bsp",
            "plu060.bsp",
        ] {
            assert_eq!(
                resolve_url(name),
                Some(format!("{NAIF_SATELLITES_URL}{name}"))
            );
        }
    }

    #[test]
    fn test_resolve_url_text_pck() {
        assert_eq!(
            resolve_url("pck00011.tpc"),
            Some("https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc".to_string())
        );
    }

    #[test]
    fn test_resolve_url_binary_pck() {
        assert_eq!(
            resolve_url("moon_pa_de440_200625.bpc"),
            Some(
                "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/moon_pa_de440_200625.bpc"
                    .to_string()
            )
        );
    }

    #[test]
    fn test_resolve_url_frame_kernel() {
        assert_eq!(
            resolve_url("moon_080317.tf"),
            Some(
                "https://naif.jpl.nasa.gov/pub/naif/generic_kernels/fk/satellites/moon_080317.tf"
                    .to_string()
            )
        );
    }

    #[test]
    fn test_resolve_url_full_url_passthrough() {
        let url = "https://example.com/custom.bsp";
        assert_eq!(resolve_url(url), Some(url.to_string()));
    }

    #[test]
    fn test_resolve_url_unknown() {
        assert_eq!(resolve_url("unknown.xyz"), None);
    }

    #[test]
    fn test_download_or_cache_cached_file() {
        // A file already in data_dir is served without any network access.
        // It must look like a real SPK: the cache validates what it adopts.
        let dir = tempfile::tempdir().unwrap();
        let test_file = dir.path().join("test.bsp");
        let mut bytes = b"DAF/SPK ".to_vec();
        bytes.extend(std::iter::repeat_n(0u8, 2048));
        std::fs::write(&test_file, &bytes).unwrap();

        let result = download_or_cache("test.bsp", Some(dir.path())).unwrap();
        assert_eq!(std::fs::read(result).unwrap(), bytes);
    }

    #[test]
    fn test_download_or_cache_unknown_file() {
        let dir = tempfile::tempdir().unwrap();
        let result = download_or_cache("unknown.xyz", Some(dir.path()));
        assert!(result.is_err());
    }

    /// Verify all known download endpoints respond to HEAD requests.
    ///
    /// This catches broken URLs in CI without streaming large files.
    #[test]
    #[cfg(feature = "download")]
    #[ignore = "makes live HEAD requests to JPL and NAIF"]
    fn test_known_endpoints_reachable() {
        let filenames = [
            "de421.bsp",
            "de405.bsp",
            "de430t.bsp",
            "jup365.bsp",
            "pck00011.tpc",
            "moon_pa_de440_200625.bpc",
        ];

        let client = reqwest::blocking::Client::builder()
            .timeout(std::time::Duration::from_secs(15))
            .build()
            .expect("Failed to build HTTP client");

        for filename in filenames {
            let url = resolve_url(filename).expect("resolve_url returned None");
            let response = client
                .head(&url)
                .send()
                .unwrap_or_else(|e| panic!("HEAD request failed for {}: {}", url, e));

            assert!(
                response.status().is_success(),
                "Endpoint {} returned HTTP {}",
                url,
                response.status()
            );
        }
    }
}

/// Return an unsupported-operation error: built without `download`, or a
/// browser host that must fetch bytes asynchronously.
#[cfg(all(
    not(feature = "datastore"),
    any(not(feature = "download"), target_arch = "wasm32")
))]
fn download_file<P: AsRef<Path>>(_url: &str, _path: P) -> Result<()> {
    Err(downloads_unavailable())
}

/// Return an unsupported-operation error: built without `download`, or a
/// browser host that must fetch bytes asynchronously.
#[cfg(all(
    not(feature = "datastore"),
    any(not(feature = "download"), target_arch = "wasm32")
))]
pub fn download_file_with_progress<P: AsRef<Path>>(_url: &str, _path: P) -> Result<()> {
    Err(downloads_unavailable())
}

#[cfg(all(
    not(feature = "datastore"),
    any(not(feature = "download"), target_arch = "wasm32")
))]
pub(crate) fn downloads_unavailable() -> StarfieldError {
    StarfieldError::IoError(io::Error::new(
        io::ErrorKind::Unsupported,
        "Network downloads are unavailable (starfield-core built without the `download` feature, \
         or on wasm32); place the file in the cache directory or use the in-memory parsers",
    ))
}
