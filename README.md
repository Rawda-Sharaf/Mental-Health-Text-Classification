# Mental-Health Status Classification from Text

Classifies short statements into one of seven mental-health status labels (Normal, Depression, Suicidal, Anxiety, Stress, Bipolar, Personality Disorder) using classical NLP: text cleaning, TF-IDF or Count features, and a linear SVM or Multinomial Naive Bayes.

## Results

Accuracy on a stratified 20% test set (10,537 statements):

| Features | Linear SVM | Multinomial Naive Bayes |
|---|---|---|
| **TF-IDF (10,000 unigrams)** | **76.80%** | 65.17% |
| Count vectors (10,000 unigrams) | 74.81% | 70.15% |

- TF-IDF with a linear SVM is the best combination.
- Naive Bayes trains much faster but loses 6 to 12 points of accuracy.
- Accuracy is the only metric reported. With seven unbalanced classes, per-class recall (especially for the Suicidal class) would say more about how useful the model is.

## Approach

1. **Cleaning:** lowercase, remove HTML tags, URLs, digits, punctuation and NLTK English stop words.
2. **Split:** stratified 80/20 split of 52,681 statements.
3. **Features:** TF-IDF and Count vectors, each limited to 10,000 unigrams.
4. **Models:** linear SVM and Multinomial Naive Bayes on both feature sets.

A spelling-correction step with TextBlob is defined in the notebook but was not run, because it is too slow for 52,000 statements.

## Dataset

[Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health) on Kaggle: statements gathered from several public mental-health datasets (Reddit and Twitter posts), each tagged with one status. The notebook downloads it with `kagglehub`.

## Limitations and next steps

- Add a per-class classification report and confusion matrix.
- Try class weights for the smaller classes, and a fine-tuned transformer such as DistilBERT for comparison.
- This is a text-classification exercise. It is not a diagnostic tool.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook mental_health_text_classification.ipynb
```

The linear SVM takes several minutes to train on CPU.

## Author

Rawda Khaled Mohamed · [GitHub](https://github.com/Rawda-Sharaf) · [LinkedIn](https://www.linkedin.com/in/rawda-khaled-sharaf)
