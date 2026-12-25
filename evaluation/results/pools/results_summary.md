| arm | rows | AI/human | wall min | pooled AUC | rec@1% FPR | prec@1% | rec@5% FPR | prec@5% | base-LM AUC range | chat AUC | ESL FP @1%/5% | humanized P(AI) (AI / human) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) PR#10 replication control | 19199 | 11809/7390 | 124.8 | 0.926 | 11.41% | 91.9% | 59.00% | 92.1% | 0.841–0.960 | 0.948 | 0.0% / 0.8% | 0.860 / 0.489 |
| (b) (a) + 8k pools-human | 27197 | 11901/15296 | 181.3 | 0.936 | 7.98% | 88.8% | 64.02% | 92.7% | 0.865–0.959 | 0.956 | 0.0% / 0.6% | 0.832 / 0.345 |
| (b-matched) size-matched pools-human swap | 19195 | 11818/7377 | 131.6 | 0.927 | 15.56% | 93.9% | 55.53% | 91.7% | 0.849–0.961 | 0.954 | 0.0% / 0.4% | 0.889 / 0.465 |
| (c) (b) + multifamily humanized hard negs | 28600 | 13296/15304 | 191.2 | 0.929 | 6.26% | 86.1% | 56.71% | 91.8% | 0.856–0.970 | 0.949 | 0.0% / 0.2% | 0.970 / 0.564 |

### Per-length-bin pooled recall @5% FPR
| arm | <200 | 200-400 | >400 |
|---|---|---|---|
| (a) PR#10 replication control | 31.04% (n=6169) | 35.44% (n=5466) | 23.12% (n=1713) |
| (b) (a) + 8k pools-human | 37.70% (n=6169) | 35.69% (n=5466) | 17.75% (n=1713) |
| (b-matched) size-matched pools-human swap | 35.44% (n=6169) | 30.13% (n=5466) | 10.80% (n=1713) |
| (c) (b) + multifamily humanized hard negs | 34.35% (n=6169) | 31.80% (n=5466) | 13.95% (n=1713) |
