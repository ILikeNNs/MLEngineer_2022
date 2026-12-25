# Plagiarism Detector (scikit-learn + SageMaker)

A binary classifier that labels a short text answer as plagiarized or not, based on how
similar it is to a Wikipedia source text. The model is trained and deployed with Amazon
SageMaker.

Part of the Udacity Machine Learning Engineer Nanodegree (2021/2022).

## How it works

1. **Preprocessing** - texts are lowercased and stripped of non-alphanumeric characters,
   and plagiarism categories are mapped to numerical and binary labels.
2. **Feature engineering** - two kinds of similarity features are calculated:
   - *containment*: the share of an answer's n-grams that also appear in the source text
     (calculated for n = 1 to 6),
   - *longest common subsequence* of words, normalized by the length of the answer.
3. **Feature selection** - `c_1`, `c_5` and `lcs_word` are kept, based on the correlation
   between features.
4. **Training** - a logistic regression with an L1 penalty (`saga` solver) is trained on
   70 answers and evaluated on 25. The split is stratified by task and plagiarism category.

## Results

The model reached **0.96 accuracy** on the test set: 24 of 25 answers were classified
correctly, with one false positive.

## Files

| File | Description |
| --- | --- |
| `2_Plagiarism_Feature_Engineering.ipynb` | Preprocessing, feature engineering, and creation of the train/test files |
| `3_Training_a_Model.ipynb` | Training, deployment and evaluation on SageMaker |
| `helpers.py` | Text processing and train/test split helpers |
| `problem_unittests.py` | Tests called from the feature engineering notebook |
| `source_sklearn/train.py` | SageMaker training script |

## Running it

The notebooks are meant to be run on a SageMaker notebook instance, in order:

1. Run `2_Plagiarism_Feature_Engineering.ipynb`. The data is not included in this
   repository; uncomment the download cell at the top to fetch it into `data/`. The
   notebook writes `train.csv` and `test.csv` to `plagiarism_data/`.
2. Run `3_Training_a_Model.ipynb`, which uploads these files to S3, then trains, deploys
   and evaluates the model.

SageMaker endpoints are billed for as long as they run, so delete them when you are done.

The illustrations in the first notebook (`notebook_ims/`) are not included in this
repository.

## Data

A slightly modified version of the corpus described in: Clough, P. and Stevenson, M.
*Developing a Corpus of Plagiarised Short Answers*, Language Resources and Evaluation.
It consists of 95 answers and 5 source texts.
