//! Sky-region selection over the DR4 GaiaSource bulk partitions.
//!
//! ESA partitions every source_id-based DR4 table into a shared set of 1788
//! HEALPix tiles ("regions") at nested levels 2 to 6 (GDR4 documentation,
//! section 18.5.3.1). A region name is a hexadecimal level-0 tile `0`..`B`
//! followed by one base-4 digit `0`..`3` per further level, so `B332` is
//! level-3 nested pixel `((11·4 + 3)·4 + 3)·4 + 2`. A source belongs to the
//! region containing the level-12 HEALPix index encoded in its source_id
//! (`source_id >> 35`), not to the region of its final position.
//!
//! Within a region the archive splits the rows, sorted by source_id, over one
//! or more files (`GaiaSource_<region>_<sector>_<part>.parquet`); the index
//! files do not publish per-file source_id ranges, so selection is per region.

use super::{artifact, error};
use crate::gaia::common::Cone;
use starfield_core::data::source_utils::datastore::{Artifact, Datastore};
use starfield_core::data::source_utils::datastore_error;
use starfield_core::Result;
use std::{fmt, fs, io::Read, ops::Range, path::Path};

/// Deepest HEALPix level indexable in a `u64` nested index.
pub const MAX_DEPTH: u8 = 29;
/// HEALPix level encoded in the top bits of a Gaia source_id.
pub const SOURCE_ID_DEPTH: u8 = 12;
/// `source_id >> SOURCE_ID_SHIFT` is the level-12 nested HEALPix index.
pub const SOURCE_ID_SHIFT: u32 = 35;
/// Default padding added to a cone when selecting partitions, radians (1′).
///
/// Partitioning uses the source_id HEALPix, assigned from the source's
/// original position; ESA notes the final position may lie slightly outside
/// the region. The padding keeps such sources near a cone edge selectable.
pub const DEFAULT_MARGIN_RAD: f64 = std::f64::consts::PI / (180.0 * 60.0);

/// Level-12 nested HEALPix index encoded in a Gaia source_id.
pub fn source_id_healpix12(source_id: u64) -> u64 {
    source_id >> SOURCE_ID_SHIFT
}

/// A DR4 partition region: a nested HEALPix tile named in ESA's notation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Dr4Region {
    depth: u8,
    index: u64,
}

impl Dr4Region {
    /// Tile at `depth` with nested `index`.
    pub fn new(depth: u8, index: u64) -> Result<Self> {
        if depth > MAX_DEPTH || index >= 12 << (2 * u32::from(depth)) {
            return Err(error(format!("invalid HEALPix tile {depth}/{index}")));
        }
        Ok(Self { depth, index })
    }

    /// Parse ESA's notation, e.g. `000`, `0010` or `B332`.
    pub fn parse(name: &str) -> Result<Self> {
        let invalid = || error(format!("invalid DR4 region name {name:?}"));
        let mut chars = name.chars();
        let base = chars
            .next()
            .and_then(|c| c.to_digit(16))
            .filter(|&b| b < 12 && !name.starts_with(|c: char| c.is_ascii_lowercase()))
            .ok_or_else(invalid)?;
        let mut index = u64::from(base);
        let mut depth = 0u8;
        for c in chars {
            let digit = c.to_digit(4).ok_or_else(invalid)?;
            depth += 1;
            if depth > MAX_DEPTH {
                return Err(invalid());
            }
            index = index * 4 + u64::from(digit);
        }
        Ok(Self { depth, index })
    }

    /// Tile containing the level-12 HEALPix index of `source_id`.
    pub fn of_source_id(source_id: u64) -> Self {
        Self {
            depth: SOURCE_ID_DEPTH,
            index: source_id_healpix12(source_id),
        }
    }

    pub fn depth(&self) -> u8 {
        self.depth
    }

    /// Nested HEALPix index at [`Self::depth`].
    pub fn index(&self) -> u64 {
        self.index
    }

    /// Nested level-29 index range covered by this tile.
    pub fn depth29_range(&self) -> Range<u64> {
        let shift = 2 * u32::from(MAX_DEPTH - self.depth);
        (self.index << shift)..((self.index + 1) << shift)
    }

    /// Range of source_id values whose encoded HEALPix lies in this tile.
    /// Tiles finer than level 12 give their level-12 parent's range.
    pub fn source_id_range(&self) -> Range<u64> {
        let index = self.index >> (2 * u32::from(self.depth.saturating_sub(SOURCE_ID_DEPTH)));
        let shift = SOURCE_ID_SHIFT + 2 * u32::from(SOURCE_ID_DEPTH.saturating_sub(self.depth));
        (index << shift)..((index + 1) << shift)
    }

    /// Whether `other` lies inside (or equals) this tile.
    pub fn contains(&self, other: &Self) -> bool {
        other.depth >= self.depth
            && other.index >> (2 * u32::from(other.depth - self.depth)) == self.index
    }

    /// Whether `source_id` is assigned to this tile by the archive.
    pub fn contains_source_id(&self, source_id: u64) -> bool {
        self.contains(&Self::of_source_id(source_id))
    }
}

impl fmt::Display for Dr4Region {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let base = self.index >> (2 * u32::from(self.depth));
        write!(f, "{base:X}")?;
        for level in (0..self.depth).rev() {
            write!(f, "{}", (self.index >> (2 * u32::from(level))) & 3)?;
        }
        Ok(())
    }
}

/// A sky area to select partitions or rows for.
#[derive(Debug, Clone)]
pub enum SkySelection {
    /// A cone in ICRS RA/Dec at the catalogue reference epoch.
    Cone(Cone),
    /// Nested HEALPix cells, all at `depth` (0..=29).
    Cells { depth: u8, cells: Vec<u64> },
}

impl SkySelection {
    /// Cone from degrees.
    pub fn cone(ra_deg: f64, dec_deg: f64, radius_deg: f64) -> Self {
        Self::Cone(Cone::from_degrees(ra_deg, dec_deg, radius_deg))
    }

    /// Sorted, merged level-29 index ranges that cover this selection, with
    /// cones widened by `margin_rad`. A superset: whole cells are included.
    pub fn depth29_coverage(&self, margin_rad: f64) -> Result<Vec<Range<u64>>> {
        let mut ranges = match self {
            Self::Cone(cone) => {
                let radius = cone.radius_rad + margin_rad;
                let finite = [cone.ra_rad, cone.dec_rad, radius]
                    .iter()
                    .all(|v| v.is_finite());
                if !finite
                    || radius < 0.0
                    || margin_rad < 0.0
                    || cone.dec_rad.abs() > std::f64::consts::FRAC_PI_2
                {
                    return Err(error("invalid cone"));
                }
                if radius >= std::f64::consts::PI {
                    let sky = Dr4Region::new(0, 0)?.depth29_range().start
                        ..Dr4Region::new(0, 11)?.depth29_range().end;
                    return Ok(vec![sky]);
                }
                let bmoc = cdshealpix::nested::cone_coverage_approx(
                    SOURCE_ID_DEPTH,
                    cone.ra_rad.rem_euclid(std::f64::consts::TAU),
                    cone.dec_rad,
                    radius,
                );
                let shift = 2 * u32::from(MAX_DEPTH - SOURCE_ID_DEPTH);
                bmoc.to_ranges()
                    .iter()
                    .map(|r| (r.start << shift)..(r.end << shift))
                    .collect::<Vec<_>>()
            }
            Self::Cells { depth, cells } => cells
                .iter()
                .map(|&c| Dr4Region::new(*depth, c).map(|r| r.depth29_range()))
                .collect::<Result<Vec<_>>>()?,
        };
        ranges.sort_by_key(|r| r.start);
        let mut merged: Vec<Range<u64>> = Vec::with_capacity(ranges.len());
        for r in ranges {
            match merged.last_mut() {
                Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
                _ => merged.push(r),
            }
        }
        Ok(merged)
    }

    /// Whether a catalogue position lies in the selection (exact for cones).
    pub fn contains_radec_deg(&self, ra_deg: f64, dec_deg: f64) -> bool {
        match self {
            Self::Cone(cone) => cone.contains_radec_deg(ra_deg, dec_deg),
            Self::Cells { depth, cells } => {
                let hash = cdshealpix::nested::hash(
                    *depth,
                    ra_deg.to_radians(),
                    dec_deg
                        .to_radians()
                        .clamp(-std::f64::consts::FRAC_PI_2, std::f64::consts::FRAC_PI_2),
                );
                cells.contains(&hash)
            }
        }
    }
}

/// Whether `range` intersects any of the sorted, disjoint `coverage` ranges.
pub(super) fn intersects(coverage: &[Range<u64>], range: &Range<u64>) -> bool {
    let i = coverage.partition_point(|c| c.end <= range.start);
    coverage.get(i).is_some_and(|c| c.start < range.end)
}

/// One GaiaSource Parquet file listed in ESA's bulk index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dr4Partition {
    /// Path relative to GaiaSource, e.g. `data/region=000/sector_001/GaiaSource_000_001_001.parquet`.
    pub path: String,
    pub region: Dr4Region,
    /// Size from `_data_file_sizes.txt`.
    pub bytes: u64,
    /// Lower-case hex MD5 from `_MD5SUM.txt`, when that index was supplied.
    pub md5: Option<String>,
}

impl Dr4Partition {
    /// Datastore descriptor with the indexed size as `expected_bytes`.
    pub fn artifact(&self) -> Result<Artifact> {
        Ok(artifact(&self.path)?.with_expected_bytes(self.bytes))
    }

    /// Check a downloaded copy against the indexed size and MD5.
    pub fn verify(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut file = fs::File::open(path)?;
        if file.metadata()?.len() != self.bytes {
            return Err(error(format!("{}: size mismatch", self.path)));
        }
        let Some(want) = &self.md5 else {
            return Ok(());
        };
        let mut context = md5::Context::new();
        let mut buffer = vec![0u8; 1 << 20];
        loop {
            let n = file.read(&mut buffer)?;
            if n == 0 {
                break;
            }
            context.consume(&buffer[..n]);
        }
        if format!("{:x}", context.compute()) != *want {
            return Err(error(format!("{}: MD5 mismatch", self.path)));
        }
        Ok(())
    }
}

/// Typed index of the DR4 GaiaSource bulk partitions.
#[derive(Debug, Clone)]
pub struct Dr4PartitionIndex {
    /// Sorted by region (sky order), then path.
    partitions: Vec<Dr4Partition>,
}

const SIZES_FILE: &str = "_data_file_sizes.txt";
const MD5_FILE: &str = "_MD5SUM.txt";

impl Dr4PartitionIndex {
    /// Parse `_data_file_sizes.txt` (`./path<TAB>bytes`) and, optionally,
    /// `_MD5SUM.txt` (`md5  ./path`). Both must list the same files.
    /// Regions must not nest; a trimmed index is accepted.
    pub fn from_index_text(sizes: &str, md5sums: Option<&str>) -> Result<Self> {
        let pattern = regex::Regex::new(
            r"^(?:\./)?(data/region=([0-9AB][0-3]*)/sector_[0-9]+/GaiaSource_([0-9AB][0-3]*)_[0-9]+_[0-9]+\.parquet)$",
        )
        .map_err(error)?;
        let mut partitions = Vec::new();
        for line in sizes.lines().filter(|l| !l.trim().is_empty()) {
            let (path, bytes) = line
                .split_once('\t')
                .ok_or_else(|| error(format!("{SIZES_FILE}: malformed line {line:?}")))?;
            let caps = pattern
                .captures(path.trim())
                .filter(|c| c[2] == c[3])
                .ok_or_else(|| error(format!("{SIZES_FILE}: unexpected path {path:?}")))?;
            partitions.push(Dr4Partition {
                path: caps[1].to_owned(),
                region: Dr4Region::parse(&caps[2])?,
                bytes: bytes
                    .trim()
                    .parse()
                    .map_err(|e| error(format!("{SIZES_FILE}: {path}: {e}")))?,
                md5: None,
            });
        }
        if partitions.is_empty() {
            return Err(error(format!("{SIZES_FILE}: no partitions")));
        }
        partitions.sort_by(|a, b| {
            (a.region.depth29_range().start, &a.path)
                .cmp(&(b.region.depth29_range().start, &b.path))
        });
        if partitions.windows(2).any(|w| w[0].path == w[1].path) {
            return Err(error(format!("{SIZES_FILE}: duplicate path")));
        }
        if partitions.windows(2).any(|w| {
            w[0].region != w[1].region
                && w[0].region.depth29_range().end > w[1].region.depth29_range().start
        }) {
            return Err(error(format!("{SIZES_FILE}: nested regions")));
        }
        if let Some(text) = md5sums {
            let positions: std::collections::HashMap<String, usize> = partitions
                .iter()
                .enumerate()
                .map(|(i, p)| (p.path.clone(), i))
                .collect();
            let mut seen = 0;
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let (sum, path) = line
                    .split_once(char::is_whitespace)
                    .ok_or_else(|| error(format!("{MD5_FILE}: malformed line {line:?}")))?;
                let path = path.trim();
                let path = path.strip_prefix("./").unwrap_or(path);
                if sum.len() != 32 || !sum.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(error(format!("{MD5_FILE}: bad digest for {path}")));
                }
                let i = *positions
                    .get(path)
                    .ok_or_else(|| error(format!("{MD5_FILE}: {path} not in {SIZES_FILE}")))?;
                if partitions[i]
                    .md5
                    .replace(sum.to_ascii_lowercase())
                    .is_some()
                {
                    return Err(error(format!("{MD5_FILE}: duplicate {path}")));
                }
                seen += 1;
            }
            if seen != partitions.len() {
                return Err(error(format!("{MD5_FILE} omits files in {SIZES_FILE}")));
            }
        }
        Ok(Self { partitions })
    }

    /// Fetch and parse both index files through `store` (small text files,
    /// cached like any other artifact).
    pub fn fetch(store: &Datastore) -> Result<Self> {
        let read = |name: &str| -> Result<String> {
            let path = store.get(&artifact(name)?).map_err(datastore_error)?;
            Ok(fs::read_to_string(path)?)
        };
        Self::from_index_text(&read(SIZES_FILE)?, Some(&read(MD5_FILE)?))
    }

    /// All partitions in sky order.
    pub fn partitions(&self) -> &[Dr4Partition] {
        &self.partitions
    }

    /// Distinct regions in sky order.
    pub fn regions(&self) -> Vec<Dr4Region> {
        let mut regions: Vec<_> = self.partitions.iter().map(|p| p.region).collect();
        regions.dedup();
        regions
    }

    /// Total indexed bytes.
    pub fn total_bytes(&self) -> u64 {
        self.partitions.iter().map(|p| p.bytes).sum()
    }

    /// Whether the regions tile the whole sky (false for a trimmed index).
    pub fn covers_sky(&self) -> bool {
        let covered: u64 = self
            .regions()
            .iter()
            .map(|r| r.depth29_range().end - r.depth29_range().start)
            .sum();
        covered == 12 << (2 * u32::from(MAX_DEPTH))
    }

    /// Files of the region the archive assigns `source_id` to.
    pub fn partitions_for_source_id(&self, source_id: u64) -> Vec<&Dr4Partition> {
        self.partitions
            .iter()
            .filter(|p| p.region.contains_source_id(source_id))
            .collect()
    }

    /// Minimal partition list for `selection`, padding cones by
    /// [`DEFAULT_MARGIN_RAD`].
    pub fn select_partitions(&self, selection: &SkySelection) -> Result<Vec<&Dr4Partition>> {
        self.select_partitions_with_margin(selection, DEFAULT_MARGIN_RAD)
    }

    /// Every file whose region's source_id range intersects the selection,
    /// with cones widened by `margin_rad`. Rows are not filtered; use
    /// [`super::Dr4Reader::open_selection`] for that.
    pub fn select_partitions_with_margin(
        &self,
        selection: &SkySelection,
        margin_rad: f64,
    ) -> Result<Vec<&Dr4Partition>> {
        let coverage = selection.depth29_coverage(margin_rad)?;
        Ok(self
            .partitions
            .iter()
            .filter(|p| intersects(&coverage, &p.region.depth29_range()))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZES: &str = include_str!("../../../data/gaia/dr4/index/_data_file_sizes.excerpt.txt");
    const MD5: &str = include_str!("../../../data/gaia/dr4/index/_MD5SUM.excerpt.txt");

    fn index() -> Dr4PartitionIndex {
        Dr4PartitionIndex::from_index_text(SIZES, Some(MD5)).unwrap()
    }

    fn names(parts: &[&Dr4Partition]) -> Vec<String> {
        let mut names: Vec<_> = parts.iter().map(|p| p.region.to_string()).collect();
        names.dedup();
        names
    }

    #[test]
    fn region_names_round_trip_and_match_footer_ranges() {
        for name in ["000", "0010", "B332", "A113321", "0000120303102"] {
            assert_eq!(Dr4Region::parse(name).unwrap().to_string(), name);
        }
        for bad in ["", "C00", "04", "0x", "b332"] {
            assert!(Dr4Region::parse(bad).is_err(), "{bad}");
        }
        // Parquet footer source_id min/max >> 35, read by HTTP Range
        // 2026-12-21: GaiaSource_0010_001_001 [1048576, 1310718],
        // GaiaSource_B332_001_002 [201039309, 201064447],
        // GaiaSource_A113321_001_001 [174034944, 174039039].
        for (name, lo, hi) in [
            ("0010", 1048576u64, 1310718u64),
            ("B332", 201039309, 201064447),
            ("A113321", 174034944, 174039039),
        ] {
            let r = Dr4Region::parse(name).unwrap();
            let ids = r.source_id_range();
            assert!(ids.contains(&(lo << 35)) && ids.contains(&((hi << 35) | ((1 << 35) - 1))));
            assert!(r.contains_source_id(lo << 35));
            assert!(!r.contains_source_id(ids.end));
        }
        // Row 0 of the thumbnail: healpix_id "0000120303102".
        let sid = 3490472677434752;
        assert_eq!(Dr4Region::of_source_id(sid).to_string(), "0000120303102");
        assert!(Dr4Region::parse("000").unwrap().contains_source_id(sid));
    }

    #[test]
    fn parses_excerpt_with_checksums() {
        let index = index();
        assert_eq!(index.partitions().len(), 124);
        assert_eq!(index.regions().len(), 84);
        assert!(!index.covers_sky());
        let p = &index.partitions()[0];
        assert_eq!(
            p.path,
            "data/region=000/sector_001/GaiaSource_000_001_001.parquet"
        );
        assert_eq!(p.bytes, 250284572);
        assert_eq!(p.md5.as_deref(), Some("41168b74b704f5ad05cd3a170dab787c"));
        let a = p.artifact().unwrap();
        assert_eq!(a.expected_bytes, Some(250284572));
        let b = index
            .partitions()
            .iter()
            .find(|p| p.region.to_string() == "B332")
            .unwrap();
        assert!(b.artifact().is_ok(), "A/B regions are valid artifacts");
        assert_eq!(index.partitions_for_source_id(201039309 << 35).len(), 2);
    }

    /// Full-index check: set DR4_INDEX_DIR to a directory holding ESA's
    /// `_data_file_sizes.txt` and `_MD5SUM.txt`.
    #[test]
    #[ignore = "needs the full ESA index files"]
    fn full_index_tiles_the_sky() {
        let dir = std::path::PathBuf::from(std::env::var("DR4_INDEX_DIR").unwrap());
        let sizes = fs::read_to_string(dir.join(SIZES_FILE)).unwrap();
        let md5 = fs::read_to_string(dir.join(MD5_FILE)).unwrap();
        let index = Dr4PartitionIndex::from_index_text(&sizes, Some(&md5)).unwrap();
        assert!(index.covers_sky());
        assert_eq!(index.regions().len(), 1788);
        let depths: Vec<_> = index.regions().iter().map(|r| r.depth()).collect();
        assert_eq!(depths.iter().min(), Some(&2));
        assert_eq!(depths.iter().max(), Some(&6));
        let cone = SkySelection::cone(83.8, -5.4, 1.0);
        let picked = index.select_partitions(&cone).unwrap();
        let bytes: u64 = picked.iter().map(|p| p.bytes).sum();
        println!(
            "{} files, {} regions, {} bytes; Orion 1-degree cone: {} files, {} bytes",
            index.partitions().len(),
            index.regions().len(),
            index.total_bytes(),
            picked.len(),
            bytes
        );
    }

    #[test]
    fn rejects_inconsistent_indexes() {
        let one = "./data/region=000/sector_001/GaiaSource_000_001_001.parquet\t1\n";
        assert!(Dr4PartitionIndex::from_index_text(one, None).is_ok());
        let nested =
            format!("{one}./data/region=0001/sector_001/GaiaSource_0001_001_001.parquet\t1\n");
        assert!(Dr4PartitionIndex::from_index_text(&nested, None).is_err());
        let mismatch = "./data/region=000/sector_001/GaiaSource_001_001_001.parquet\t1\n";
        assert!(Dr4PartitionIndex::from_index_text(mismatch, None).is_err());
        assert!(Dr4PartitionIndex::from_index_text(one, Some("")).is_err());
        assert!(Dr4PartitionIndex::from_index_text("", None).is_err());
    }

    /// Expected regions from healpy `query_disc(4096, nest=True,
    /// inclusive=True)` mapped to region prefixes (independent oracle).
    #[test]
    fn known_cones_select_expected_regions() {
        let index = index();
        for (ra, dec, radius, want) in [
            (46.44496478160871, 4.391208075939117, 0.01, vec!["000"]),
            (
                56.25,
                19.47122063449069,
                0.5,
                vec!["0010", "0011", "0012", "0013"],
            ),
            (
                45.0,
                41.81031489577859,
                0.2,
                vec!["0033", "0122", "0211", "0300"],
            ),
            (40.0, 25.0, 3.0, vec!["002", "0030", "0032"]),
            (60.0, 10.0, 4.0, vec!["000", "0010"]),
        ] {
            let got = index
                .select_partitions_with_margin(&SkySelection::cone(ra, dec, radius), 0.0)
                .unwrap();
            assert_eq!(names(&got), want, "cone ({ra}, {dec}, {radius})");
        }
        let cells = SkySelection::Cells {
            depth: 3,
            cells: vec![4, 5],
        };
        let got = index.select_partitions(&cells).unwrap();
        assert_eq!(names(&got), vec!["0010", "0011"]);
    }

    #[test]
    fn every_thumbnail_source_is_selected_by_a_tiny_cone() {
        let index = index();
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("data/gaia/dr4/thumbnail-eight.parquet");
        let rows = super::super::Dr4Reader::open(path, f64::INFINITY)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(rows.len(), 8);
        for e in rows {
            let home = index.partitions_for_source_id(e.core.source_id);
            assert!(!home.is_empty());
            let selected = index
                .select_partitions_with_margin(
                    &SkySelection::cone(e.core.ra, e.core.dec, 1e-6),
                    0.0,
                )
                .unwrap();
            for p in home {
                assert!(selected.contains(&p), "{} not selected", p.path);
            }
        }
    }

    #[test]
    fn cone_coverage_handles_edges() {
        assert!(SkySelection::cone(0.0, 95.0, 1.0)
            .depth29_coverage(0.0)
            .is_err());
        assert!(SkySelection::cone(0.0, 0.0, f64::NAN)
            .depth29_coverage(0.0)
            .is_err());
        let all = SkySelection::cone(10.0, -30.0, 180.0)
            .depth29_coverage(0.0)
            .unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[0], 0..12 << 58);
        assert!(SkySelection::Cells {
            depth: 2,
            cells: vec![192]
        }
        .depth29_coverage(0.0)
        .is_err());
        let polar = SkySelection::cone(359.9, 89.99, 0.05)
            .depth29_coverage(DEFAULT_MARGIN_RAD)
            .unwrap();
        assert!(!polar.is_empty());
    }
}
