| # | Kept change | Claimed gain | Gain on new seeds (95% interval) | Seeds better | Verdict |
|---:|---|---:|---:|---:|---|
| 1 | increased CNN width | +0.0088 | +0.00842 (+0.004612 to +0.01223) | 10 of 10 | held up |
| 2 | added BatchNorm after convs | +0.0244 | +0.02252 (+0.01996 to +0.02508) | 10 of 10 | held up |
| 3 | added random rotation (10 degrees) | +0.0004 | -8e-05 (-0.0004049 to +0.0002449) | 3 of 10 | not enough evidence |
| 4 | increased rotation range to 15 degrees | +0.0002 | -8e-05 (-0.0002006 to +4.065e-05) | 1 of 10 | did not hold up |
| 5 | added third conv layer | +0.016 | +0.01806 (+0.0171 to +0.01902) | 10 of 10 | held up |
| 6 | widened channels (64-128-256) | +0.0006 | +0.002 (+0.001299 to +0.002701) | 10 of 10 | held up |
| 7 | label smoothing 0.1 | +0.0004 | -0.00118 (-0.00249 to +0.0001303) | 2 of 10 | not enough evidence |

4 held up, 1 did not hold up, 2 not enough evidence; 0 could not be run.
First to last version: +0.04966 on new seeds (+0.04635 to +0.05297); the loop's own scores say +0.0508.
