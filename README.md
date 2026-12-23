# Flood Risk Prediction

Seven regression models compared on the same task: predicting flood probability from 20 meteorological, topographic, hydrologic and infrastructure features, with 1.1M labelled records.

Final project for CSE 572 (Data Mining), Arizona State University, by Saurabh Nilesh Dusane, Hrisika Akila Jagdeep and Neeraj Suresh Narayanan.

[Case study](https://portfolio-website-two-sigma-63.vercel.app/projects/urban-flood-risk) · [Results](#results) · [Run it](#run-it)

## Data

[Kaggle Playground Series, Season 4 Episode 5](https://www.kaggle.com/competitions/playground-series-s4e5): 1,117,957 labelled rows, 20 numeric features, and a continuous target, `FloodProbability`, from 0.285 to 0.725. The competition data is synthetic, so these scores compare models; they don't measure how well real floods can be predicted. It isn't included in this repository.

## Results

From `run_experiments.py`, on a held-out 40% of the labelled rows ([`results.json`](results/metrics/results.json)):

| Model | R² | RMSE | MAE | Training time |
| --- | --- | --- | --- | --- |
| **Linear regression (SGD)** | **0.844** | 0.0201 | 0.0158 | 2 s |
| XGBoost | 0.759 | 0.0250 | 0.0206 | 7 s |
| LightGBM | 0.748 | 0.0256 | 0.0211 | 5 s |
| K-nearest neighbours ¹ | 0.597 | 0.0321 | 0.0259 | < 1 s |
| Gradient boosting ² | 0.579 | 0.0331 | 0.0272 | 20 s |
| Random forest | 0.567 | 0.0336 | 0.0275 | 233 s |

¹ Trained on 50,000 rows and scored on 10,000. ² Trained on 100,000 rows.

In a second comparison, the larger models ran with and without engineered features ([chart](results/figures/baseline_vs_engineered_comparison.png), validation R²):

| Model | Original features | With engineered features |
| --- | --- | --- |
| **Neural network** | **0.859** | **0.860** |
| LightGBM | 0.828 | 0.828 |
| XGBoost | 0.821 | 0.821 |
| Gradient boosting | 0.761 | 0.761 |
| Random forest | 0.614 | 0.609 |

- The neural network did best, at 0.86.
- Plain linear regression reached 0.84 in two seconds of training, ahead of every tree ensemble in both tables.
- Engineered features changed the scores by less than 1%.

`run_experiments.py` doesn't train the neural network; its code is in [`src/models/neural_network.py`](src/models/neural_network.py). The tree ensembles score differently in the two tables because the runs used different settings.

## Run it

Needs Python 3.9 to 3.11. Download `train.csv` from the competition page into `data/raw/`, then:

```bash
pip install -r requirements.txt
python run_experiments.py
```

This trains the six models in the table and writes the metrics and figures to `results/`.

## Layout

```
run_experiments.py   trains and scores six models, saves metrics and figures
notebooks/           exploration, preprocessing, baselines, advanced models, evaluation
src/                 preprocessing, feature engineering, evaluation, one file per model
results/             saved metrics and figures
```
