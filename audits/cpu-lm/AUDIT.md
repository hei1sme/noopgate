| # | Kept change | Claimed gain | Gain on new seeds (95% interval) | Seeds better | Verdict |
|---:|---|---:|---:|---:|---|
| 1 | batch size 32 -> 8 (4x more steps) | +0.4717 | +0.5512 (+0.4923 to +0.61) | 10 of 10 | held up |
| 2 | learning rate 1e-3 -> 3e-3 | +0.1354 | +0.2701 (+0.1865 to +0.3536) | 10 of 10 | held up |
| 3 | depth 4 -> 2 (2x more steps) | +0.03916 | +0.06085 (+0.04267 to +0.07904) | 10 of 10 | held up |
| 4 | Muon for transformer matrices, AdamW for embeddings | +0.05813 | +0.0971 (+0.07662 to +0.1176) | 10 of 10 | held up |
| 5 | depth 2 -> 3 with Muon | +0.0313 | -0.008993 (-0.02961 to +0.01163) | 4 of 10 | not enough evidence |

4 held up, 0 did not hold up, 1 not enough evidence; 0 could not be run.
First to last version: +0.9702 on new seeds (+0.8494 to +1.091); the loop's own scores say +0.7358.
