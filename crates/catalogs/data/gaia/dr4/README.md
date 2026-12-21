# Gaia DR4 fixture

thumbnail-eight.parquet contains the first eight rows of ESA's
https://cdn.gea.esac.esa.int/Gaia/gdr4/GaiaSource/_thumbnail.parquet
downloaded 2026-12-09. Extracted with PyArrow (all columns retained, ZSTD).
It is real catalog data, not synthetic astrometry. The upstream thumbnail
is a sample, not a complete regional catalog.

Gaia data credit: ESA Gaia mission and Gaia Data Processing and Analysis
Consortium (DPAC), https://www.cosmos.esa.int/web/gaia/credits .


The four Nss*.parquet fixtures retain the first row of each solution_type
present in the first region=000/sector_001 partition of the corresponding
Non-single_stars table, downloaded 2026-12-09. They cover JerkColour,
Orbital/alternative/poorly-constrained, AstroSpectroSB1/SB2, alternative
acceleration/jerk/multiple, VIMF/VIML and several non-astrometric types.
VIMA2/VIMA4/VIMO require analytic tests: they were not present in these
particular real-data excerpts.

thumbnail-eight-expected.json holds PyArrow's reading of every column the
DR4 reader loads, for rows 0, 1 and 5, plus the 5x5 astrometric covariance
computed with NumPy. Regenerate with
`python expected_columns.py thumbnail-eight.parquet > thumbnail-eight-expected.json`
(written with pyarrow from the fink venv, 2026-12-21).

index/_data_file_sizes.excerpt.txt and index/_MD5SUM.excerpt.txt are the
lines of ESA's https://cdn.gea.esac.esa.int/Gaia/gdr4/GaiaSource/_data_file_sizes.txt
(S3 LastModified 2026-11-30) and _MD5SUM.txt (2026-11-24) for every region
in level-0 tile 0 plus regions B332 and A113321 (124 of 2,813 files),
downloaded 2026-12-21 and filtered with
`grep -E '/region=(0[0-3]*|B332|A113321)/'`. Lines are unchanged.
