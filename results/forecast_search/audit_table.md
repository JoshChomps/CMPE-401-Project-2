| Forecaster | Val MAE (°C) | Val RMSE | Test MAE (°C) | Test RMSE |
| :--- | :---: | :---: | :---: | :---: |
| Persistence (last observed T) | 4.544 | 5.833 | 4.246 | 5.460 |
| 24 h diurnal naive | 2.613 | 3.431 | 2.509 | 3.264 |
| Ridge regression on the 120 × 7 window | 2.174 | 2.824 | 2.118 | 2.706 |
| Official `LSTM(32)`, 10 epochs, chronological batches (seeds 42–44: 2.387 / 2.402 / 2.361) | 2.419 | 3.086 | 2.383 | 3.030 |
| Same, training windows shuffled every epoch (seeds 42–44: 2.032 / 2.041 / 2.009) | 2.141 | 2.763 | 2.027 | 2.570 |
