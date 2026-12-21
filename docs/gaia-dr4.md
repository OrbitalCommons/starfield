# Gaia DR4

Enable starfield/gaia-dr4 (or starfield-catalogs/dr4).
gaia::dr4::Dr4Reader streams the astrometric projection from native
Parquet partitions; Dr4Entry retains GaiaCore, radial velocity, RUWE,
astrometry_origin, winning_source_id_astro and reliability flags.
This projection does not claim to expose every DR4 field.

The reader projects 68 of the 123 gaia_source columns; the others are
never decoded. Loaded beyond the position core:

- GaiaCore: random_index, l, b, ecl_lon, ecl_lat, G flux and error,
  phot_g_n_obs, phot_variable_flag (DR4's NON_VARIABLE maps to
  VarFlag::NotVariable), astrometric_n_obs_al, astrometric_excess_noise
  and astrometric_primary_flag. DR4 publishes no duplicated_source,
  astrometric_excess_noise_sig or matched_observations; these stay None.
- astrometric_params (3, 31 or 95), pseudocolour and its error,
  tentative_parallax_bias, nu_eff_used_in_astrometry and
  rv_used_in_astrometry.
- Dr4Correlations: the ten 5-parameter correlations and the five
  pseudocolour correlations (6-parameter solutions only).
- bp_rp: the DR3 BpRpPhotometry type with BP/RP mean magnitudes, fluxes,
  flux errors, n_obs and bp_rp. DR4 has no bp_g, g_rp,
  phot_bp_rp_excess_factor or phot_proc_mode; those fields are None.
- Dr4Quality: astrometric_sigma5d_max, visibility_periods_used,
  ipd_frac_multi_peak, ipd_gof_harmonic_amplitude, blended and
  astrometric_gof_al.

Dr4Entry::covariance_5x5 returns the covariance of (ra*, dec, parallax,
pmra, pmdec) as `σ_i σ_j ρ_ij`, with ra* = Δα cos δ. Units are mas for
ra*, dec and parallax and mas/yr for proper motion, so entries are mas²,
mas²/yr or mas²/yr². For 6-parameter solutions it is the marginal 5×5
block. It is None when any of the five errors or ten correlations is null.

gaia::dr4::artifact_for describes checked nested paths for GaiaSource and
the acceleration, two-body, multiple-orbit and VIM tables. Use Datastore
with these descriptors under its normal caching policy. The archive
_MD5SUM.txt remains the checksum authority; artifact magic checks alone
do not verify the archive MD5. DR4 is not wired into the CSV-only
Downloader or gaia-excerpt tool. The legacy releases are unchanged.

Region-aware selection: GaiaSource is 2,813 Parquet files (about 581 GB)
in 1,788 regions. ESA partitions every source_id table into nested HEALPix tiles at levels 2 to 6
(GDR4 documentation, section 18.5.3.1). A region name is a hex level-0 tile
`0`–`B` plus one base-4 digit per extra level, so `region=B332` is level 3,
nested pixel `((11·4+3)·4+3)·4+2`. Rows go to the region holding the
level-12 HEALPix index in their source_id (`source_id >> 35`). A region
holds one or more files (`GaiaSource_<region>_<sector>_<part>.parquet`),
split by sorted source_id. The index files give no per-file ranges, so
selection works per region.

gaia::dr4::Dr4PartitionIndex parses `_data_file_sizes.txt` and
`_MD5SUM.txt`. `from_index_text` takes the text, so it works offline.
`fetch(&Datastore)` downloads both through the datastore. Each
Dr4Partition carries its path, region, size and MD5. `artifact()` sets
`expected_bytes`, and `verify(path)` checks size and MD5.
`covers_sky()` reports whether the index tiles the whole sphere, so a
truncated index can be detected.

`select_partitions(&SkySelection)` returns every file whose region meets a
cone (`SkySelection::cone(ra, dec, radius)` in degrees) or a set of nested
HEALPix cells (`SkySelection::Cells { depth, cells }`). Cone coverage is
cdshealpix's approximate (superset) coverage at level 12. ESA notes that a
source's final position can sit slightly outside the region its source_id
assigns, so cones are padded by `partitions::DEFAULT_MARGIN_RAD` (1′).
`select_partitions_with_margin` sets this padding. Example: a 1° cone in
Orion selects 5 files (944 MB) out of 581 GB.

`Dr4Reader::open_selection(path, mag_limit, &selection)` skips row groups
whose source_id min/max statistics miss the padded selection. Then it yields
only rows whose catalogue (ra, dec) at J2017.5 lies in the selection
(exactly, for cones). Published files have about three ~500k-row groups, so
the row-group skip saves at most a few-fold. The per-row filter still
decodes every row in the groups that remain.

`artifact_for` accepts `region=A…`/`B…` paths and `_data_file_sizes.txt`.
Before, its digit-only region pattern rejected the 817 files (503
regions) in level-0 tiles 10 and 11.

gaia::dr4::nss::read_models reads native NSS partitions. Join by the main
row's astrometry_origin table and winning_source_id_astro. Purely
spectroscopic/eclipsing solutions without a sky-plane orbit are skipped;
unknown solution types error. Full model parameters can be retained via
serde and evaluated using coordinates::nonlinear::NonlinearAstrometry.

The model is barycentric tangent-plane astrometry. Units are Julian TCB
years, radians for base coordinates, mas for sky-plane offsets, mas/year
for proper motion, and days relative to J2017.5 for periastron. The
centered acceleration/jerk basis is not an ordinary Taylor expansion.
A model's correction at its reference epoch need not vanish.

VIM requires a positive calibrated G flux/reference-flux ratio at the
observation epoch. Missing reference flux in published rows is retained
as None; no instrumental-count substitution or constant-flux assumption
is made. Covariance propagation and observer-dependent apparent-place
effects are outside this API. Polynomial extrapolation outside the
observing interval is not guaranteed to remain physically meaningful.

References (checked 2026-12-09):

- https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_main_source_catalogue/ssec_dm_gaia_source.html
- https://gea.esac.esa.int/archive/documentation/GDR4/Data_analysis/chap_cu4nss/sec_cu4nss_astrobin/ssec_cu4nss_astrobin_models.html
- https://arxiv.org/html/2612.02820v1 (sections 3.1.2 and 3.1.3)
- https://cdn.gea.esac.esa.int/Gaia/gdr4/GaiaSource/

Offline tests include real ESA Parquet excerpts with provenance, centered
polynomial identities, circular and eccentric orbital phase checks, an
independent true-anomaly Campbell-projection oracle and explicit VIM flux
errors. They are numerical/ingestion checks, not observational validation
of every DR4 solution. Every column the reader loads is compared, for rows
0, 1 and 5 of the thumbnail fixture, against values PyArrow reads
(crates/catalogs/data/gaia/dr4/expected_columns.py writes
thumbnail-eight-expected.json), including the 5×5 covariance computed in
NumPy.
