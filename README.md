# Taiwan Bankruptcy Prediction

# What Does ENN Trade for Its Score?
### Borderline Erasure in Naive Bayes Bankruptcy Prediction

**Course:** DSCI 515 – Statistical Learning

**Team Members:** Anuska Acharya, Tejaswi Nallagutta, Vignesh Gutta

## Project Overview

This project investigates the impact of Edited Nearest Neighbors (ENN) undersampling on corporate bankruptcy prediction using Gaussian Naive Bayes.

We reproduce the baseline experiment from Wang and Liu (2021) and extend it using Explainable AI (SHAP) and stress testing to understand whether ENN improves predictive performance at the cost of model reliability.

## Research Objectives

- Reproduce the baseline bankruptcy prediction results.
- Evaluate whether ENN's performance improvement is statistically significant.
- Investigate how ENN affects financial feature importance using SHAP.
- Examine whether ENN makes predictions more sensitive to small changes in financial ratios.
- Evaluate the robustness of the experimental findings.

## Dataset

The project uses the Taiwan Bankruptcy Prediction dataset.

- Total companies: 6,819
- Financial features: 95
- Bankrupt companies: 220
- Non-bankrupt companies: 6,599

The dataset is highly imbalanced, making bankruptcy prediction a challenging classification problem.

Dataset repository: https://github.com/anuska58/taiwan_dataset

## Methodology

Two Gaussian Naive Bayes models are compared:

- **Model A:** Gaussian Naive Bayes without ENN.
- **Model B:** Gaussian Naive Bayes with ENN.

The experimental workflow includes:

1. Data exploration and preprocessing.
2. Logarithmic transformation and MinMax scaling.
3. Repeated stratified 10-fold cross-validation with three repetitions.
4. Performance evaluation using F2-score, F1-score, precision, recall, and confusion matrices.
5. Corrected resampled t-test.
6. KernelSHAP validation and exact Naive Bayes feature contributions.
7. Top-three feature concentration analysis.
8. Borderline-company stress testing and random-feature controls.
9. Additional robustness and sensitivity analyses.

## Key Findings

- ENN improved the average F2-score from 0.4017 to 0.4289, but the improvement was not statistically significant.
- Feature concentration analysis did not establish a statistically significant increase in concentration after ENN.
- Stress testing showed fewer observed prediction flips with ENN, contrary to our initial hypothesis. However, the differences were not statistically significant.
- The experimental evidence did not support the proposed Borderline Erasure hypothesis under the conditions tested.

## Technologies and Libraries

- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-learn
- SciPy
- SHAP
- Matplotlib

## How to Run the Project

1. Download or open `Taiwan_Bankrupcy_Project.ipynb` in Google Colab.
2. Install the required libraries using the notebook's setup cells.
3. Select Runtime → Run all.
4. Review the experimental results and visualizations.

The dataset is loaded directly from GitHub, eliminating the need for personal Google Drive access.

## Limitations and Future Work

The findings are limited to the dataset, models, and experimental conditions considered. Extreme feature contributions and the small number of prediction flips require careful interpretation.

Future work could include Random Forest with TreeSHAP, alternative sampling techniques, variance-smoothing analysis, and validation using additional bankruptcy datasets.

## AI Usage Disclosure

ChatGPT was used to assist with understanding statistical learning concepts, developing and debugging Python code, interpreting experimental results, and improving written explanations. The project team is responsible for reviewing the code, methodology, and reported findings.

## Reference

Wang, H., & Liu, X. (2021). Undersampling bankruptcy prediction: Taiwan bankruptcy data. PLOS ONE, 16(7), e0254030.

## Acknowledgments

This project was developed as part of the DSCI 515 Statistical Learning course.
