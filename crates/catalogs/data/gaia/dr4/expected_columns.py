"""Regenerate thumbnail-eight-expected.json from thumbnail-eight.parquet.

Reads the fixture with PyArrow (independent of the Rust Arrow/Parquet reader)
and records, for rows 0, 1 and 5, every column the DR4 projection loads plus
the 5x5 astrometric covariance (ra*, dec, parallax, pmra, pmdec), computed in
float64 from the float32 errors and correlations as C_ij = s_i s_j rho_ij.

    python expected_columns.py thumbnail-eight.parquet > thumbnail-eight-expected.json
"""

import json
import sys

import numpy as np
import pyarrow.parquet as pq

ROWS = [0, 1, 5]
COLUMNS = [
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
    "tentative_parallax_bias",
    "nu_eff_used_in_astrometry",
    "rv_used_in_astrometry",
    "ra_dec_corr",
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
]
PARAMS = ["ra", "dec", "parallax", "pmra", "pmdec"]


def covariance(row):
    sigma = [row[f"{p}_error"] for p in PARAMS]
    if any(s is None for s in sigma):
        return None
    c = np.diag(np.square(np.array(sigma, dtype=np.float64)))
    for i in range(5):
        for j in range(i + 1, 5):
            rho = row[f"{PARAMS[i]}_{PARAMS[j]}_corr"]
            if rho is None:
                return None
            c[i, j] = c[j, i] = float(sigma[i]) * float(sigma[j]) * float(rho)
    return c.tolist()


def main(path):
    table = pq.read_table(path)
    rows = table.to_pylist()
    out = []
    for i in ROWS:
        row = rows[i]
        out.append(
            {
                "row": i,
                "source_id": row["source_id"],
                "columns": {name: row[name] for name in COLUMNS},
                "covariance_5x5": covariance(row),
            }
        )
    json.dump({"rows": out}, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
