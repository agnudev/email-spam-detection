# Email Spam Detection Using Machine Learning

**Student:** S. UJWALA
**Course / section:** AIML-NOV
**Date:** 23/12/2026

## Abstract

This project builds a supervised text classifier that labels a short message as **ham** (legitimate) or **spam**. It uses the UCI SMS Spam Collection, converts text to TF-IDF features, and trains logistic regression. A fixed stratified train/test split supports an independent evaluation. The accompanying program saves the measured metrics, a classification report, a confusion matrix, and a model that can classify new messages. The dataset consists of SMS messages, so the work demonstrates a method relevant to email filtering but does not establish performance on email.

## 1. Problem statement

Unwanted messages can contain advertising, scams, or misleading links. Manually sorting every message is inconvenient. The goal is to train a machine-learning model to recognize patterns in labeled message text and predict whether a new message is spam. The model is an aid for learning and demonstration, not an infallible decision maker.

## 2. Objectives

- Prepare a real, labeled text dataset for classification.
- Convert words and short phrases into numeric features.
- Train a supervised binary classifier.
- Evaluate it with metrics that reveal both missed spam and legitimate messages incorrectly flagged.
- Demonstrate prediction on new text and explain limitations.

## 3. Dataset

The UCI SMS Spam Collection is a public corpus of 5,574 labeled SMS messages. Its labels are `ham` and `spam`. The script downloads the archive from UCI on first run, removes exact duplicate messages and invalid or empty rows, then reports the post-cleaning count and class counts in `results/metrics.json`. Because the dataset contains SMS rather than email, the project title follows the assignment topic but the measured claims are limited to this SMS corpus.

## 4. Method

### 4.1 Text representation

TF-IDF (term frequency–inverse document frequency) represents each message as a numeric vector. It gives weight to terms that occur in a message while reducing the influence of terms common across many messages. The model uses word unigrams and bigrams (single words and adjacent two-word phrases), lowercases text, and removes very rare terms. This retains useful phrases such as “claim now” without requiring a manually written keyword list.

### 4.2 Classifier

Logistic regression learns a weighted combination of the TF-IDF features and returns class probabilities. It is a strong, relatively interpretable baseline for text classification. Balanced class weights help account for the dataset having many more ham messages than spam messages.

### 4.3 Evaluation design

The data is divided once into 80% training and 20% test examples. Stratification preserves approximately the same class proportions in both sets; a fixed random seed makes the split repeatable. The model is fit only on training data and evaluated on the held-out test data. No tuning is performed on the test set.

The script reports accuracy, spam precision, spam recall, and spam F1, together with a confusion matrix. Precision matters because a false positive may hide a legitimate message. Recall matters because a false negative lets spam through. F1 summarizes their balance. Accuracy is included but should not be used alone when classes are imbalanced.

## 5. Results


| Measure | Your measured value |
|---|---:|
| Records after duplicate removal | 5,169 |
| Training / test examples | 4,135 / 1,034 |
| Accuracy | 97.78% |
| Spam precision | 90.91% |
| Spam recall | 91.60% |
| Spam F1 | 91.25% |

After cleaning, the dataset contained 4,516 ham messages and 653 spam messages. The held-out test set contained 903 ham and 131 spam messages. The model correctly classified 891 ham and 120 spam messages. It incorrectly flagged 12 ham messages as spam (false positives) and missed 11 spam messages (false negatives).

![Confusion matrix for held-out SMS test set](results/confusion_matrix.png)

| Actual label | Predicted ham | Predicted spam |
|---|---:|---:|
| Ham | 891 | 12 |
| Spam | 11 | 120 |

## 6. How to run and demonstrate

Install Python 3.10+ and dependencies with `python -m pip install -r requirements.txt`, then run `python spam_detector.py --train`. The program downloads and caches the UCI data, trains the model, and writes outputs to `results/`. For a live demonstration, run `python spam_detector.py --predict "Congratulations! You have won a free prize. Call now!"` and explain that the displayed score estimates spam probability and can be wrong.

## 7. Conclusion

This project demonstrates a complete supervised-learning workflow for text: public labeled data, TF-IDF feature extraction, model fitting, held-out evaluation, and prediction on new input. On this run, the model achieved 97.78% accuracy and 91.25% spam F1. It missed 11 spam messages and incorrectly flagged 12 legitimate messages in the test set. The work is a useful baseline for SMS spam detection; additional data and validation on a representative email dataset would be necessary before making claims about email performance.

## 8. Limitations and future improvements

The corpus is older and contains SMS, not email. Language, writing style, and spam tactics change over time. A random split from one dataset may overstate performance on future messages. The model may also treat harmless context as a spam signal. Future work could evaluate on a current, licensed email corpus, use a time-based split, inspect representative errors, compare Naive Bayes and linear SVM, and tune a threshold based on the cost of false positives versus missed spam.

## 9. References

1. Almeida, T. A., Gómez Hidalgo, J. M., & Yamakami, A. (2011). “Contributions to the study of SMS Spam Filtering: New Collection and Results.” *Proceedings of the 2011 ACM Symposium on Document Engineering*.
2. UCI Machine Learning Repository. *SMS Spam Collection*. [Dataset page](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). DOI: 10.24432/C5CC84.
3. scikit-learn developers. *TfidfVectorizer* and *LogisticRegression* documentation.

## Viva / presentation questions

1. What does TF-IDF do, and why is text converted into numbers?
2. Why separate training examples from test examples?
3. Why can accuracy be misleading for an imbalanced dataset?
4. What is the difference between spam precision and spam recall?
5. Why does this SMS result not prove the same performance for email?
6. What errors would be most harmful in a real inbox, and how could the threshold be adjusted?
