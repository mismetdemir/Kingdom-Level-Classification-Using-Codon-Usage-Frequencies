# Kingdom-Level Classification Using Codon Usage Frequencies

This project uses codon usage frequency data to classify organisms into biological kingdom groups using classical machine learning models. The study compares raw codon frequency features with Centered Log-Ratio (CLR) transformed features and evaluates multiple classifiers.

## Project Overview

Codon usage bias reflects biological and evolutionary differences between organisms. In this project, codon frequency patterns are used as features for kingdom-level classification.

The main goals are:

* Preprocess codon usage data
* Compare different machine learning classifiers
* Evaluate raw codon frequencies and CLR-transformed features
* Select the best-performing model
* Visualize results using plots, PCA, heatmaps, and confusion matrix

## Dataset

The project uses the **Codon Usage Dataset** from the UCI Machine Learning Repository.

Dataset link:
https://archive.ics.uci.edu/dataset/577/codon+usage

## Methods

The following machine learning models were tested:

* Logistic Regression
* Support Vector Machine (SVM)
* Gaussian Naive Bayes
* Random Forest
* Gradient Boosting Classifier

The models were evaluated using stratified cross-validation, accuracy, precision, recall, and weighted F1-score.

## Results

The best-performing model was **Support Vector Machine (SVM)** using raw codon usage features.

Final model performance:

* Test Accuracy: **0.9505**
* Weighted F1-score: **0.9506**

Although CLR transformation improved visualization in some analyses, raw codon usage features produced better classification performance.

## Requirements

Install the required Python libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## How to Run

Place the dataset file `codon_usage.csv` in the same directory as the Python script.

Then run:

```bash
python CodonUsage.py
```

## Output

The script produces:

* Target class distribution plot
* Codon correlation heatmap
* Model performance comparison plots
* Precision-recall comparison
* Confusion matrix
* Classification report
* Mean codon usage heatmaps
* PCA visualizations

## Conclusion

This project shows that codon usage frequencies can be used effectively for kingdom-level classification. Classical machine learning models, especially SVM, can achieve strong performance without requiring deep learning methods.
