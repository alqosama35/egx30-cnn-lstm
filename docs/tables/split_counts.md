# Split counts

A window for target row `t` uses `m` input rows `X[t - m + 1 : t + 1]` and the next-day close `Price[t + 1]` as its label. The first and last target dates are the boundary dates returned by the split for each split's first and last target row. Raw CSV rows covered counts the contiguous rows touched by a split, including the `m - 1` history rows of its first window and the target row of its last window, so adjacent splits overlap by `m` rows (the previous split's last target row is part of the next split's first window).

| m | Split | Windows | First target date | Last target date | Raw CSV rows covered |
|---:|---|---:|---|---|---:|
| 5 | train | 2,157 | 2014-01-09 | 2022-11-14 | 2,162 |
| 5 | validation | 240 | 2022-11-15 | 2023-11-12 | 245 |
| 5 | test | 599 | 2023-11-13 | 2026-05-04 | 604 |
| 21 | train | 2,146 | 2014-02-03 | 2022-11-21 | 2,167 |
| 21 | validation | 238 | 2022-11-22 | 2023-11-15 | 259 |
| 21 | test | 596 | 2023-11-16 | 2026-05-04 | 617 |
| 42 | train | 2,130 | 2014-03-04 | 2022-11-28 | 2,172 |
| 42 | validation | 237 | 2022-11-29 | 2023-11-21 | 279 |
| 42 | test | 592 | 2023-11-22 | 2026-05-04 | 634 |
