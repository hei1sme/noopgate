| # | Kept change | Claimed gain | Gain on new seeds (95% interval) | Seeds better | Verdict |
|---:|---|---:|---:|---:|---|
| 1 | mini-batch SGD (batch_size=32) | +0.1419 | +0.1514 (+0.1236 to +0.1791) | 10 of 10 | held up |
| 2 | shrink MLP to [8,8,1] (105 params) | +0.001662 | +0.04077 (+0.006885 to +0.07465) | 9 of 10 | held up |
| 3 | shrink MLP to [4,4,1] (37 params) | +0.004648 | -0.02048 (-0.06278 to +0.02183) | 4 of 10 | not enough evidence |
| 4 | per-param gradient clipping at +/-1.0 | +6.6e-05 | +0.0001134 (-0.003053 to +0.003279) | 4 of 10 | not enough evidence |

2 held up, 0 did not hold up, 2 not enough evidence; 0 could not be run.
First to last version: +0.1718 on new seeds (+0.1328 to +0.2108); the loop's own scores say +0.1483.
