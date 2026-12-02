# PRODUCTION DATA DISTRIBUTION HEALTHY

- **Timestamp:** `2026-12-02T09:48:57.159640+00:00`
- **Drifted features:** 0 / 13
- **Drift share:** 0.0%
- **Reference samples:** 16000
- **Current samples:** 203

## Feature-level results

| Feature | Method | Drift | Metric |
|---|---|---|---|
| `disaster_type` | total_variation_distance | PASS | distance=0.0873 |
| `location` | total_variation_distance | PASS | distance=0.0438 |
| `latitude` | Kolmogorov-Smirnov | PASS | p-value=0.60623; KS=0.0531 |
| `longitude` | Kolmogorov-Smirnov | PASS | p-value=0.36825; KS=0.0641 |
| `affected_population` | Kolmogorov-Smirnov | PASS | p-value=0.25713; KS=0.0707 |
| `estimated_economic_loss_usd` | Kolmogorov-Smirnov | PASS | p-value=0.33451; KS=0.0660 |
| `response_time_hours` | Kolmogorov-Smirnov | PASS | p-value=0.63130; KS=0.0521 |
| `aid_provided` | Kolmogorov-Smirnov | PASS | p-value=1.00000; KS=0.0196 |
| `infrastructure_damage_index` | Kolmogorov-Smirnov | PASS | p-value=0.09089; KS=0.0871 |
| `year` | Kolmogorov-Smirnov | PASS | p-value=1.00000; KS=0.0098 |
| `month` | Kolmogorov-Smirnov | PASS | p-value=0.99992; KS=0.0224 |
| `economic_loss_per_person` | Kolmogorov-Smirnov | PASS | p-value=0.12742; KS=0.0827 |
| `no_affected_population` | Kolmogorov-Smirnov | PASS | p-value=0.99828; KS=0.0266 |

## Recommended action

No drift threshold was crossed. Continue monitoring production inputs.
