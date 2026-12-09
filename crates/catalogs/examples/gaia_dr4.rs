//! Read a downloaded native DR4 partition with a G magnitude limit.
use starfield_catalogs::gaia::dr4::Dr4Reader;
fn main() -> starfield_core::Result<()> {
    let path = std::env::args()
        .nth(1)
        .expect("usage: gaia_dr4 PATH.parquet");
    for entry in Dr4Reader::open(path, 16.0)?.take(10) {
        let entry = entry?;
        println!(
            "Gaia DR4 {}: ({}, {}) deg, epoch {}, origin {}",
            entry.core.source_id,
            entry.core.ra,
            entry.core.dec,
            entry.core.ref_epoch,
            entry.astrometry_origin
        );
    }
    Ok(())
}
