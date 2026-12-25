# Sentiment Analysis Web App (PyTorch + SageMaker)

An end-to-end deployment of a sentiment classifier for movie reviews. An LSTM is
trained on the IMDb dataset with Amazon SageMaker, deployed behind an endpoint, and
called from a simple web page through API Gateway and AWS Lambda.

Part of the Udacity Machine Learning Engineer Nanodegree (2021/2022).

## How it works

```
index.html  ->  API Gateway  ->  Lambda  ->  SageMaker endpoint (predict.py)
```

1. **Preprocessing** - HTML tags and stopwords are removed, words are lowercased and
   stemmed, and each review is encoded as 500 integers using a 5,000-word vocabulary
   (`0` = no word, `1` = infrequent word).
2. **Training** - `train.py` trains an `LSTMClassifier` with the Adam optimizer and
   binary cross-entropy loss (10 epochs, hidden dimension of 200).
3. **Inference** - `predict.py` accepts a raw text review, applies the same
   preprocessing, and returns `1` (positive) or `0` (negative).

## Results

| Evaluation | Accuracy |
| --- | --- |
| Full test set (25,000 reviews), preprocessed input | 0.850 |
| 500 test reviews sent as raw text to the custom endpoint | 0.828 |

## Files

| File | Description |
| --- | --- |
| `LukaszKorona - Project1.ipynb` | Main notebook: data preparation, training, deployment and testing |
| `LukaszKorona - Project1.html` | HTML export of the notebook |
| `train.py` | SageMaker training script |
| `predict.py` | SageMaker inference script |
| `index.html` | Web page for submitting a review |

## Running it

The notebook is meant to be run on a SageMaker notebook instance with a PyTorch kernel.
It installs `sagemaker==1.72.0` and downloads the IMDb dataset itself.

- The notebook expects the scripts in the layout of the original Udacity template:
  `train/train.py` and `serve/predict.py`.
- The template files `model.py` (`LSTMClassifier`), `utils.py` (preprocessing helpers)
  and `requirements.txt` are **not included** in this repository.
- To use the web page, create the Lambda function and API described in the notebook, then
  set the form's `action` in `index.html` to your own API URL.

SageMaker endpoints are billed for as long as they run, so delete them when you are done.

## Data

Maas, Andrew L., et al.
[Learning Word Vectors for Sentiment Analysis](http://ai.stanford.edu/~amaas/data/sentiment/).
ACL 2011.
