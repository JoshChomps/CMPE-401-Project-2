| Forecaster | Val MAE (°C) | Val RMSE | Test MAE (°C) | Test RMSE |
| :--- | :---: | :---: | :---: | :---: |
| Persistence (last observed T) | 4.544 | 5.833 | 4.246 | 5.460 |
| 24 h diurnal naive | 2.613 | 3.431 | 2.509 | 3.264 |
| Ridge regression on the 120 × 7 window | 2.174 | 2.824 | 2.118 | 2.706 |
| Official `LSTM(32)`, 10 epochs (seeds 42–44: 2.059 / 2.019 / 2.050) | 2.142 | 2.761 | 2.043 | 2.593 |
