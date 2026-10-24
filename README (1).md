# Air Pollutant Concentration Predictor

A Streamlit web app that acts as a **virtual sensor**: it predicts the concentration of a chosen air pollutant from the other sensor and weather readings using a Decision Tree Regressor. Built for the Virtual Sensor Deployment Project by House Falcons, Chemical Engineers' Learning League (ChELL), Jadavpur University.

## Features

- Predict any of 9 targets: CO(GT), PT08.S1(CO), NMHC(GT), PT08.S2(NMHC), NOx(GT), PT08.S3(NOx), NO2(GT), PT08.S4(NO2), PT08.S5(O3)
- Uses the other 12 variables as inputs (sensor responses, reference gas concentrations, temperature, absolute and relative humidity)
- Input fields are range-validated against the dataset's observed ranges
- Dark-themed UI with a sidebar and usage instructions

## Dataset

[UCI Air Quality dataset](https://archive.ics.uci.edu/dataset/360/air+quality): 9,357 hourly records from a multisensor device in an Italian city. Missing values are encoded as `-200`; the app replaces them with `NaN` and fills each column with its median.

## Model Performance

Evaluated with an 80-20 train/test split (`random_state=42`) using the same Decision Tree Regressor and 12 input features as the app:

| Target | R² | MAE | RMSE |
|---|---|---|---|
| CO(GT) | 0.783 | 0.373 | 0.646 |
| PT08.S1(CO) | 0.887 | 50.24 | 72.17 |
| NMHC(GT) | 0.421 | 27.16 | 112.69 |
| PT08.S2(NMHC) | 1.000* | 0.332 | 2.558 |
| NOx(GT) | 0.854 | 40.21 | 74.71 |
| PT08.S3(NOx) | 0.709 | 59.82 | 133.47 |
| NO2(GT) | 0.774 | 12.85 | 20.84 |
| PT08.S4(NO2) | 0.942 | 51.35 | 82.87 |
| PT08.S5(O3) | 0.845 | 107.35 | 154.56 |

MAE and RMSE are in each target's own units.

\* In this dataset, benzene (C6H6) is derived from the PT08.S2 sensor, so the relationship is near-deterministic and the perfect score is not meaningful.

**Limitations**
- A random split on hourly time-series data is optimistic; a chronological split would give lower, more realistic scores.
- NMHC(GT) is mostly missing in the raw data (median-imputed), hence its low R².
- The deployed app trains on the full dataset; the metrics above come from a separate evaluation.

## Tech Stack

Python, Streamlit, scikit-learn, pandas, NumPy, Matplotlib

## Getting Started

```bash
git clone <your-repo-url>
cd <your-repo-name>
pip install streamlit scikit-learn pandas numpy matplotlib openpyxl
streamlit run Regp.py
```

Make sure `AirQualityUCI.xlsx` and `chell.png.PNG` are in the same folder as `Regp.py`.

## Usage

1. Select the pollutant you want to predict.
2. Enter the values for the remaining parameters (leave unknown ones blank).
3. Click the predict button to see the estimated concentration.

## Project Structure

```
├── Regp.py               # Streamlit app
├── AirQualityUCI.xlsx    # Dataset
├── chell.png.PNG         # Sidebar logo
└── README.md
```

## Disclaimer

For educational and preliminary analysis only. Cross-verify outputs with standard laboratory procedures before any critical use.

## Author

Abir Acharya, B.Chem.E., Jadavpur University
