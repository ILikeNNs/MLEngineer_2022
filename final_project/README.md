# Starbucks Capstone Project (LightGBM + scikit-learn + SageMaker)

An analysis of how marketing offers affect customer spending, using simulated data from the
Starbucks rewards mobile app. Regression models predict a customer's **hourly spend** with
a given offer, or with no offer at all, so that the expected effect of different offers can
be compared for a single customer.

Capstone project of the Udacity Machine Learning Engineer Nanodegree (2021/2022). The full
write-up is in [the project report](STARBUCKS%20CAPSTONE%20PROJECT%20REPORT.pdf).

## How it works

1. **Preprocessing** - for each customer, transactions are attributed to an offer only
   between the moment it was viewed and its completion or expiry. Overlapping offers are
   excluded, and periods without any active offer are aggregated as a baseline.
2. **Exploratory analysis** - hourly spend is compared across customer and offer features.
3. **Modeling** - linear regression (the benchmark), random forest and LightGBM are trained
   on SageMaker. The tree-based models are tuned with SageMaker hyperparameter tuning jobs,
   and LightGBM runs in a custom Docker container.
4. **Offer comparison** - the LightGBM model predicts the hourly spend of a chosen customer
   for every offer and for no offer.

## Results

| Model | Outliers | RMSE |
| --- | --- | --- |
| Linear regression | included | 8.426 |
| Linear regression | excluded | 0.533 |
| Random forest | excluded | 0.514 |
| LightGBM | excluded | 0.513 |
| Random forest + LightGBM (average) | excluded | 0.513 |

"Excluded" means that rows above the 95th percentile of hourly spend were removed from both
the training and test data, so these scores are not directly comparable with the first row.
The outliers are valid data points, mostly customers who complete an offer right after
viewing it, and would need a separate model.

## Files

| Path | Description |
| --- | --- |
| `ExploratoryDataAnalysis.ipynb` | Data cleaning and exploratory analysis |
| `model.ipynb` | Container build, training, tuning, deployment and predictions |
| `data/` | Raw data; also the default destination for generated datasets |
| `processing/clean_data.py` | Data cleaning and dataset generation functions |
| `skscripts/` | Training scripts for linear regression and random forest |
| `docker/` | LightGBM container for SageMaker training and inference |
| `STARBUCKS CAPSTONE PROJECT REPORT.pdf` | Project report |
| `README.pdf` | Original README submitted with the project |

## Running it

The notebooks are meant to be run on a SageMaker notebook instance with Docker and access to
S3 and ECR. They can be run in any order: whichever runs first generates
`data/finaldata.csv`, and the other one reuses it. Generating it takes a while, as every
customer is processed separately.

`model.ipynb` leaves the random forest and LightGBM endpoints running, because its clean-up
cell is commented out. Uncomment and run it when you are done, as endpoints are billed for as
long as they run.

## Data

| File | Contents |
| --- | --- |
| `portfolio.json` | 10 offers: type, difficulty, reward, duration and channels |
| `profile.json` | 17,000 customers: age, gender, income and membership date |
| `transcript.json` | 306,534 events: transactions and offers received, viewed and completed |
