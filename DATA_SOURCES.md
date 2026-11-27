# Data sources

## Yarn lifetimes

The original experiment is described by Roberto Picciotto (1970), *Tensile Fatigue Characteristics of a Sized Polyester/Viscose Yarn and Their Effect on Weaving Performance*, Master's thesis, North Carolina State University. The data are distributed as the R object `piccioto` in the SMRD package. The object name has one “t” where the author's surname has two. [SMRD data documentation](https://github.com/Auburngrads/SMRD/blob/c54fa017afca7f20255291c6363194673bc2435a/man/piccioto.Rd)

The download is pinned to SMRD revision `c54fa017afca7f20255291c6363194673bc2435a`. The upstream package declares GPL (≥ 2). The acquisition script retrieves the data from the original distribution. [Source file](https://raw.githubusercontent.com/Auburngrads/SMRD/c54fa017afca7f20255291c6363194673bc2435a/data/piccioto.RData) · [Package metadata](https://github.com/Auburngrads/SMRD/blob/c54fa017afca7f20255291c6363194673bc2435a/DESCRIPTION)

| File | SHA-256 |
| --- | --- |
| Upstream `piccioto.RData` | `93a0186d233411762335882095b495252fb72eb482ff6b630208c73cc92b1f4c` |
| Export of `inches,kilocycles` in original row order, UTF-8 with LF line endings | `454e2b45f776c9a371c1ede860888cf62bacbc1a0d927363c30758b597e38b36` |

The file contains 797 records across eight specimen lengths. The calibration uses 100 specimens of length 80 inches (class 0) and 99 of length 30 inches (class 1). The two groups receive equal weight. Their lifetimes and length labels are observed. The administrative cutoff, missingness mechanism and costs are specified for the population comparison.

## Resampling

`data/bootstrap_indices.npz` gives zero-based indices within each length group in the original CSV order. Its arrays have shapes (1000, 100) for `g80` and (1000, 99) for `g30`. Each draw samples with replacement within each group. The indices were generated with NumPy's PCG64 generator, seed 20261109, drawing first the 80-inch and then the 30-inch group in each iteration.

Each draw refits the common shape and both scales. Its common overhead threshold is the minimum of the 27 positive-strength, horizon and missing-rate combinations. The reported 2.5th, 50th and 97.5th percentiles use linear interpolation across the 1,000 draw-specific minima. The bootstrap quantifies uncertainty in the yarn calibration.

## Reference files

`reported_values.csv` identifies printed table and text values by file, row and column. The multiplier converts a computed fraction to a percentage where required. `bootstrap_draws.csv.gz` records refits and the additional scenarios, and `bootstrap_grid.csv.gz` records the full 27-setting grid by draw. These are numerical comparison targets. `figure_values.json.gz` contains the manuscript's plotting coordinates. The full workflow independently calculates all five figures and uses its own bootstrap output for Figure S2.
