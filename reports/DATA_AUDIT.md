# WM-811K Data Integrity & Leakage Audit Report

- Pipeline elapsed time: `83.3 s`
- Total wafers: `811,457` across `46,293` unique lots
- Labeled clean wafers: `172,948` (systematic defects: `25,519`, `none`: `147,429`)
- Unlabeled wafers (for SQL yield/drift monitoring): `638,507`
- Degenerate wafers excluded (labeled): `2` (total degenerate: `2`)
- Invalid pixel value wafers: `0`
- `dieSize != n_valid_dies` mismatch wafers: `0`
- Unique labeled map resolutions: `344`
- Imbalance ratio (`none` / rarest defect): `989.46x`

## Exact Duplicate & Cross-Lot Leakage Audit

- Labeled total exact map-hash duplicates (incl. 100%-yield `none`): `3,252`
- Systematic defect exact map-hash duplicates: `94`
- Non-trivial defect (`n_fail >= 3`) cross-lot duplicate hashes: `91` (`182` wafers)

| Split Scheme | Train | Val | Test | Cross-Split Shared Lots | Cross-Split Shared Defect Hashes (`n_fail>=3`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Original `trianTestLabel` | 54,354 | - | 118,594 | 0 | 91 |
| Naive Random Stratified (`split_naive`) | 121,062 | 25,941 | 25,945 | 21,664 | 40 |
| **Leak-Free Lot+Hash Grouped (`split_grouped`)** | **121,057** | **25,947** | **25,944** | **0** | **0** |

## Class Distribution (`split_grouped`)

| Class | Total Clean | Train | Val | Test |
| :--- | ---: | ---: | ---: | ---: |
| `Center` | 4,294 | 3,005 | 645 | 644 |
| `Donut` | 555 | 388 | 84 | 83 |
| `Edge-Loc` | 5,189 | 3,631 | 779 | 779 |
| `Edge-Ring` | 9,680 | 6,774 | 1,453 | 1,453 |
| `Loc` | 3,593 | 2,514 | 540 | 539 |
| `Near-full` | 149 | 103 | 23 | 23 |
| `Random` | 866 | 606 | 130 | 130 |
| `Scratch` | 1,193 | 835 | 179 | 179 |
| `none` | 147,429 | 103,201 | 22,114 | 22,114 |
