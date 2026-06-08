Premier League Match Outcome Analysis

Predicting EPL match outcomes using 25 seasons of data (2000/01–2024/25), combining statistical hypothesis testing, machine learning, and a Poisson goal model.


Datasets


Download from Kaggle and place in the project root:
1. `epl_final.csv` — [EPL Match Data 2000–2025](https://www.kaggle.com/datasets/marcohuiii/english-premier-league-epl-match-data-2000-2025)
2. `premier_league_all_matches.csv` — [Last 5 Seasons + xG](https://www.kaggle.com/datasets/sinansaglam/premier-league-last-5-seasons-match-scores-and-xgs)


Methods


Notebooks 01–02: EDA and six hypothesis tests (chi-squared, ANOVA, Spearman, paired t-test) with effect sizes throughout
Notebook 03: Rolling 5-match form features with strict leakage prevention, time-based train/test split
Notebooks 04–05: Logistic regression, random forest, XGBoost — all tuned with TimeSeriesSplit CV, evaluated on log-loss
Notebook 06: Poisson goal model fitted by MLE, home advantage multiplier 1.314, full scoreline probability matrices
Notebook 07: Final model comparison, calibration, and disagreement analysis


Key Findings


The Poisson likelihood framework provided accurate probabilistic predictions but struggled to capture form and momentum, since it relies on season-level parameters rather than recent match history

XGBoost achieved the lowest log-loss of the three models, demonstrating that rolling form features carry significant predictive signal

The random forest performed comparably to XGBoost but was slightly weaker on log-loss, consistent with the general advantage of boosting over bagging for structured tabular data

All models confirmed that home advantage is a significant predictor of match outcomes

Log-loss was chosen as the evaluation metric rather than accuracy, since a model predicting 34% probability for each outcome would achieve reasonable accuracy on a balanced dataset but would be penalised correctly by log-loss
