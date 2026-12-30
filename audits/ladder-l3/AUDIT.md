| # | Kept change | Claimed gain | Gain on new seeds (95% interval) | Seeds better | Verdict |
|---:|---|---:|---:|---:|---|
| 1 | hidden_width 16->1024 | +0.1397 | +0.1271 (+0.1226 to +0.1316) | 10 of 10 | held up |
| 2 | max_epochs 2->50 | +0.118 | +0.1164 (+0.1121 to +0.1207) | 10 of 10 | held up |
| 3 | MLP -> SimpleConv | +0.1286 | +0.1278 (+0.1246 to +0.1311) | 10 of 10 | held up |
| 4 | +BatchNorm2d after each Conv | +0.0682 | +0.07782 (+0.0743 to +0.08134) | 10 of 10 | held up |
| 5 | conv_channels | +0.0554 | +0.03157 (+0.02554 to +0.0376) | 10 of 10 | held up |
| 6 | conv depth 3->4 blocks | +0.0109 | +0.04029 (+0.03269 to +0.04789) | 10 of 10 | held up |
| 7 | data_normalization none->channel REVISIT | +0.0097 | +0.00229 (-0.001595 to +0.006175) | 6 of 10 | not enough evidence |
| 8 | conv_channels | +0.0263 | +0.02688 (+0.0225 to +0.03126) | 10 of 10 | held up |

7 held up, 0 did not hold up, 1 not enough evidence; 0 could not be run.
First to last version: +0.5502 on new seeds (+0.5453 to +0.5552); the loop's own scores say +0.5568.
