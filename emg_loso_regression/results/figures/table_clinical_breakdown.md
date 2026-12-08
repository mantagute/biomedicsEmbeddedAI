| Condition | Regime | R2 | RMSE (deg) | NRMSE (%) | Pearson r |
| --- | --- | --- | --- | --- | --- |
| 0.50 Hz (Slow) | UDA Zero-Shot (0 labels) | 0.1545 | 26.39 | 20.97 | 0.6011 |
| 0.50 Hz (Slow) | Personalized (float32) | 0.6541 | 18.58 | 13.70 | 0.8310 |
| 0.50 Hz (Slow) | Personalized (ap_fixed<18,8>) | 0.6547 | 18.56 | 13.69 | 0.8318 |
| 0.75 Hz (Fast) | UDA Zero-Shot (0 labels) | 0.2304 | 25.57 | 18.69 | 0.6887 |
| 0.75 Hz (Fast) | Personalized (float32) | 0.6299 | 19.63 | 13.71 | 0.8212 |
| 0.75 Hz (Fast) | Personalized (ap_fixed<18,8>) | 0.6311 | 19.60 | 13.69 | 0.8219 |
| Isolated (Tasks 1–5) | UDA Zero-Shot (0 labels) | -0.0631 | 29.04 | 21.10 | 0.5968 |
| Isolated (Tasks 1–5) | Personalized (float32) | 0.5849 | 21.23 | 14.65 | 0.8120 |
| Isolated (Tasks 1–5) | Personalized (ap_fixed<18,8>) | 0.5857 | 21.20 | 14.63 | 0.8125 |
| Combined (Tasks 6–8) | UDA Zero-Shot (0 labels) | 0.4325 | 19.50 | 20.80 | 0.7836 |
| Combined (Tasks 6–8) | Personalized (float32) | 0.7225 | 14.82 | 15.41 | 0.8646 |
| Combined (Tasks 6–8) | Personalized (ap_fixed<18,8>) | 0.7235 | 14.79 | 15.38 | 0.8650 |
| All Tasks | UDA Zero-Shot (0 labels) | 0.1940 | 25.98 | 19.01 | 0.6477 |
| All Tasks | Personalized (float32) | 0.6429 | 19.12 | 13.32 | 0.8248 |
| All Tasks | Personalized (ap_fixed<18,8>) | 0.6437 | 19.10 | 13.30 | 0.8255 |
