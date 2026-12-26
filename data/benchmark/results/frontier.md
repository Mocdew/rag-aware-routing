# Cost vs quality frontier

> **Small sample: only some test queries are labeled, so small gaps may be noise.**

Test queries: 35 labeled of 140. Thresholds tuned on 76 training queries with cost weight 0.3.

## Operating points

Tuned thresholds first, then strategies without one. These are the fair comparisons.

| Strategy | Pass rate (95% CI) | Avg quality | Cost / query | Savings vs top | Latency | Calls | Cheap / mid / top | Frontier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Router v2 @ 0.90 | 80.0% (66%-91%) | 0.886 | $0.000474 | 80.7% | 3,888 ms | 1.00 | 40% / 60% / 0% |  |
| Router v3 @ 0.90 | 80.0% (66%-91%) | 0.886 | $0.000459 | 81.3% | 3,905 ms | 1.00 | 46% / 54% / 0% | yes |
| Cascade @ 0.15 | 77.1% (63%-91%) | 0.861 | $0.000195 | 92.0% | 2,651 ms | 1.00 | 100% / 0% / 0% | yes |
| Always cheap | 77.1% (63%-91%) | 0.861 | $0.000195 | 92.0% | 2,651 ms | 1.00 | 100% / 0% / 0% | yes |
| Always mid | 82.9% (69%-94%) | 0.900 | $0.000603 | 75.4% | 2,874 ms | 1.00 | 0% / 100% / 0% | yes |
| Always top | 77.1% (63%-91%) | 0.869 | $0.002457 | 0.0% | 4,472 ms | 1.00 | 0% / 0% / 100% |  |
| Router v1 | 77.1% (63%-89%) | 0.871 | $0.000730 | 70.3% | 3,457 ms | 1.00 | 34% / 54% / 11% |  |

## Threshold sweeps

Descriptive only: these thresholds were not chosen on training data, so the best row here is not a fair result.

| Strategy | Pass rate (95% CI) | Avg quality | Cost / query | Savings vs top | Latency | Calls | Cheap / mid / top | Frontier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Router v2 @ 0.00 | 77.1% (63%-91%) | 0.861 | $0.000195 | 92.0% | 2,651 ms | 1.00 | 100% / 0% / 0% |  |
| Router v2 @ 0.45 | 80.0% (66%-91%) | 0.869 | $0.000214 | 91.3% | 2,685 ms | 1.00 | 97% / 3% / 0% |  |
| Router v2 @ 0.60 | 82.9% (69%-94%) | 0.883 | $0.000220 | 91.0% | 2,684 ms | 1.00 | 94% / 6% / 0% |  |
| Router v2 @ 0.65 | 80.0% (66%-91%) | 0.869 | $0.000241 | 90.2% | 3,161 ms | 1.00 | 89% / 11% / 0% |  |
| Router v2 @ 0.70 | 80.0% (66%-91%) | 0.869 | $0.000252 | 89.8% | 3,339 ms | 1.00 | 86% / 14% / 0% |  |
| Router v2 @ 0.75 | 82.9% (69%-94%) | 0.897 | $0.000265 | 89.2% | 3,337 ms | 1.00 | 83% / 17% / 0% |  |
| Router v2 @ 0.80 | 82.9% (69%-94%) | 0.890 | $0.000301 | 87.8% | 3,353 ms | 1.00 | 77% / 23% / 0% |  |
| Router v2 @ 0.85 | 80.0% (66%-91%) | 0.879 | $0.000385 | 84.3% | 3,875 ms | 1.00 | 60% / 40% / 0% |  |
| Router v2 @ 0.95 | 82.9% (69%-94%) | 0.900 | $0.000584 | 76.2% | 3,058 ms | 1.00 | 23% / 74% / 3% |  |
| Router v2 @ 1.00 | 77.1% (63%-91%) | 0.869 | $0.002457 | 0.0% | 4,472 ms | 1.00 | 0% / 0% / 100% |  |
| Router v3 @ 0.00 | 77.1% (63%-91%) | 0.861 | $0.000195 | 92.0% | 2,651 ms | 1.00 | 100% / 0% / 0% |  |
| Router v3 @ 0.65 | 77.1% (63%-91%) | 0.861 | $0.000236 | 90.4% | 2,561 ms | 1.00 | 91% / 9% / 0% |  |
| Router v3 @ 0.70 | 77.1% (63%-91%) | 0.864 | $0.000372 | 84.9% | 3,913 ms | 1.00 | 66% / 34% / 0% |  |
| Router v3 @ 0.75 | 80.0% (66%-91%) | 0.886 | $0.000404 | 83.5% | 3,955 ms | 1.00 | 63% / 37% / 0% |  |
| Router v3 @ 0.80 | 80.0% (66%-91%) | 0.886 | $0.000413 | 83.2% | 3,958 ms | 1.00 | 60% / 40% / 0% |  |
| Router v3 @ 0.85 | 80.0% (66%-91%) | 0.886 | $0.000441 | 82.1% | 3,896 ms | 1.00 | 49% / 51% / 0% |  |
| Router v3 @ 0.95 | 80.0% (66%-91%) | 0.886 | $0.000513 | 79.1% | 3,783 ms | 1.00 | 37% / 60% / 3% |  |
| Router v3 @ 1.00 | 77.1% (63%-91%) | 0.869 | $0.002333 | 5.0% | 4,196 ms | 1.00 | 0% / 9% / 91% |  |
| Cascade @ 0.00 | 77.1% (63%-91%) | 0.861 | $0.000195 | 92.0% | 2,651 ms | 1.00 | 100% / 0% / 0% |  |
| Cascade @ 0.55 | 74.3% (60%-89%) | 0.847 | $0.000345 | 86.0% | 2,769 ms | 1.09 | 94% / 3% / 3% |  |
| Cascade @ 0.75 | 74.3% (60%-89%) | 0.847 | $0.000589 | 76.0% | 3,116 ms | 1.20 | 89% / 3% / 9% |  |
| Cascade @ 0.80 | 74.3% (60%-89%) | 0.847 | $0.000896 | 63.5% | 3,691 ms | 1.43 | 77% / 3% / 20% |  |
| Cascade @ 0.85 | 77.1% (63%-91%) | 0.854 | $0.001297 | 47.2% | 4,276 ms | 1.66 | 66% / 3% / 31% |  |
| Cascade @ 0.90 | 77.1% (63%-91%) | 0.854 | $0.002016 | 18.0% | 6,222 ms | 2.09 | 40% / 11% / 49% |  |
| Cascade @ 0.95 | 77.1% (63%-89%) | 0.869 | $0.002698 | -9.8% | 8,218 ms | 2.46 | 26% / 3% / 71% |  |
| Cascade @ 1.00 | 77.1% (63%-91%) | 0.869 | $0.002930 | -19.3% | 9,648 ms | 2.71 | 11% / 6% / 83% |  |

## Notes

- Cascade cost and latency add up every attempt; quality comes from the final answer.
- Frontier: no other operating point is at least as good and as cheap, and better on one of the two. Sweep points are not considered.
- Confidence intervals are wide on a small split, so small gaps may be noise.
- Thresholds that change no decision from the previous one are left out.
