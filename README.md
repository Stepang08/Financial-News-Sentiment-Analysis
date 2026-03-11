# Financial News Sentiment Analysis

A fine-tuned DistilBERT model for classifying financial news sentences as **positive**, **negative**, or **neutral**. Built using the [Financial PhraseBank](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) dataset and HuggingFace Transformers.

---

## Results

| Metric | Score |
|--------|-------|
| Accuracy | 82.1% |
| F1 Score (macro) | 80.8% |

Trained on 1,449 samples, evaluated on 363 samples.

---

## Example Predictions

```
POSITIVE (0.92) — The acquisition is expected to significantly boost margins.
NEGATIVE (0.92) — Revenue collapsed by 40% amid weakening demand.
NEUTRAL  (0.81) — The board will meet next week to discuss the annual report.
NEGATIVE (0.89) — The firm filed for bankruptcy after failing to secure funding.
POSITIVE (0.86) — The company reported record profits this quarter.
```

---

## Approach

### Dataset
The Financial PhraseBank dataset contains 4,846 sentences from financial news, each labeled as positive, negative, or neutral by financial domain experts. The raw dataset is heavily imbalanced — 2,879 neutral, 1,363 positive, and only 604 negative samples. Training on this imbalanced data would bias the model toward predicting "neutral", so **undersampling** was applied to reduce all classes to 604 samples each, resulting in a balanced dataset of 1,812 samples.

### Model
Rather than training from scratch, the project uses **transfer learning** in two stages. First, `distilbert-base-uncased-finetuned-sst-2-english` is loaded — a model that was pre-trained on billions of words and then fine-tuned on movie review sentiment. This gives the model a strong head start on understanding sentiment-related language. Second, the original 2-class classification head is replaced with a fresh 3-class head and fine-tuned on the financial data. Starting from a sentiment-aware model (rather than the base DistilBERT) improved accuracy from 81.3% to 82.1%.

### Why F1 and not just Accuracy?
Accuracy alone can be misleading for classification tasks. A model that always predicts "neutral" would achieve ~33% accuracy on a balanced dataset — but F1 score penalizes this by measuring precision and recall per class. Macro F1 is used here because all three classes are treated equally after undersampling.

---

## Project Structure

```
financial-sentiment-analysis/
│
├── Financial_sentiment_analysis.ipynb   # Main notebook
├── all-data.csv                         # Financial PhraseBank dataset
└── README.md
```

---

## How to Run

**1. Clone the repository**
```bash
git clone https://github.com/your-username/financial-sentiment-analysis.git
cd financial-sentiment-analysis
```

**2. Install dependencies**
```bash
pip install datasets transformers evaluate scikit-learn pandas
```

**3. Add the dataset**

Download `all-data.csv` from [Kaggle](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) and place it in the project root.

**4. Run the notebook**

Open `Financial_sentiment_analysis.ipynb` in Jupyter or Google Colab and run all cells in order.

> **Note:** If running in Google Colab, Cell 2 uses `files.upload()` to upload the dataset. If running locally, skip that cell and make sure `all-data.csv` is in the same directory as the notebook.

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Base model | `distilbert-base-uncased-finetuned-sst-2-english` |
| Learning rate | 2e-5 |
| Batch size | 16 |
| Epochs | 2 |
| Weight decay | 0.01 |
| Train/test split | 80% / 20% |

---

## Key Design Decisions

**Undersampling over oversampling.** Undersampling was chosen for simplicity and speed. With 604 negative samples per class the training set is still meaningful, and the balanced distribution makes macro F1 a fair metric.

**Labels mapped before splitting.** The string-to-integer label mapping (`negative→0, neutral→1, positive→2`) is applied to the full dataset before the train/test split. This avoids subtle bugs where mapping failures on one split go undetected.

**Small learning rate.** Fine-tuning uses `2e-5` rather than a typical `1e-3` learning rate. Large updates would destroy the rich language representations the model already learned during pre-training — small updates nudge the model toward the new task while preserving existing knowledge.

---

## Dependencies

- [transformers](https://github.com/huggingface/transformers)
- [datasets](https://github.com/huggingface/datasets)
- [evaluate](https://github.com/huggingface/evaluate)
- [scikit-learn](https://scikit-learn.org/)
- [pandas](https://pandas.pydata.org/)
- [PyTorch](https://pytorch.org/)
