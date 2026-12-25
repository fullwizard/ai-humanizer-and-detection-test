| arm | rows | AI/human | wall min | pooled AUC | rec@1% FPR | rec@5% FPR | base-LM AUC range | chat AUC | ESL FP @1%/5% | humanized P(AI) (AI / human) |
|---|---|---|---|---|---|---|---|---|---|---|
| (a) PR#10 replication control | 19199 | 11809/7390 | 124.8 | 0.926 | 11.41% | 59.00% | 0.841–0.960 | 0.948 | 0.0% / 0.8% | 0.860 / 0.489 |
| (b) (a) + 8k pools-human | 27197 | 11901/15296 | 181.3 | 0.936 | 7.98% | 64.02% | 0.865–0.959 | 0.956 | 0.0% / 0.6% | 0.832 / 0.345 |
| (b-matched) size-matched pools-human swap | — | — | — | *missing* | | | | | | |
| (c) (b) + multifamily humanized hard negs | — | — | — | *missing* | | | | | | |

### Per-length-bin pooled recall @5% FPR
| arm | <200 | 200-400 | >400 |
|---|---|---|---|
| (a) PR#10 replication control | 31.04% (n=6169) | 35.44% (n=5466) | 23.12% (n=1713) |
| (b) (a) + 8k pools-human | 37.70% (n=6169) | 35.69% (n=5466) | 17.75% (n=1713) |
