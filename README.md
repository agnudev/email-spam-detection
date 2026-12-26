# Email Spam Detection with Machine Learning

An end-to-end, reproducible text-classification project. It trains a TF-IDF + logistic-regression model on the **UCI SMS Spam Collection**, evaluates it on a held-out stratified test set, saves a confusion-matrix chart and metrics, and can classify a message you enter.

> This assignment topic is called email spam detection, while the readily available labeled corpus contains SMS messages. The same text-classification method applies to email, but results on this corpus should not be described as measured email performance.

## Run it

Use Python 3.10 or newer. From this folder:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python spam_detector.py --train
python spam_detector.py --predict "Congratulations! You have won a free prize. Call now!"
```

The first training run downloads the dataset from the UCI Machine Learning Repository and caches it under `data/`. Training outputs go to `results/`: `metrics.json`, `classification_report.txt`, `confusion_matrix.png`, and `spam_model.joblib`.

## Project workflow

1. Load the tab-separated public corpus; remove duplicate messages and malformed or empty rows.
2. Split into 80% training and 20% test data, stratified by ham/spam, using a fixed random seed.
3. Convert text into TF-IDF weighted word unigrams and bigrams.
4. Fit regularized logistic regression with balanced class weights.
5. Report accuracy and spam-focused precision, recall, and F1, plus a confusion matrix.
6. Save the fitted pipeline and use it for new-message predictions.

## Interpreting the results

- **Precision (spam):** Of messages flagged as spam, what share were spam? Low precision means more legitimate messages are wrongly flagged.
- **Recall (spam):** Of all spam messages in the test set, what share were caught? Low recall means more spam was missed.
- **F1 (spam):** The harmonic mean of spam precision and recall.
- **Accuracy:** Overall share classified correctly. Because ham is much more common, accuracy alone can hide poor spam detection.
- **Confusion matrix:** Rows are true labels; columns are predicted labels. Review false positives (ham called spam) and false negatives (spam called ham).

Use the numbers generated in your own run when presenting results. Do not copy a score from a different split or run.

## Limitations and responsible use

This is a learning prototype, not a production email filter. It uses an older SMS corpus, may not generalize to current email, languages, or new spam patterns, and can make errors. A probability is a model estimate, not a guarantee. Never automatically delete or block important messages based only on this demo.

## Data and references

- Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). *Contributions to the study of SMS Spam Filtering: New Collection and Results*. Proceedings of the 2011 ACM Symposium on Document Engineering.
- UCI Machine Learning Repository, [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), DOI: 10.24432/C5CC84.
- scikit-learn documentation: [TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html), [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).
