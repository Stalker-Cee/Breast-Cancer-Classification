# Breast Cancer Classification using Machine Learning

## Overview
This project focuses on classifying breast cancer tumors as **Malignant (M)** or **Benign (B)** using machine learning algorithms.

The project uses selected features from the Breast Cancer dataset and compares the performance of three classification algorithms:

- Decision Tree
- K-Nearest Neighbors (KNN)
- Logistic Regression

## Technologies & Libraries
The project is implemented in Python using the following libraries:

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

## Dataset
The dataset contains several numerical features extracted from breast cancer cell nuclei.

The following eight features are used for classification:

- radius_mean
- texture_mean
- perimeter_mean
- area_mean
- smoothness_mean
- compactness_mean
- concavity_mean
- concave points_mean

The target variable is `diagnosis`, which represents the tumor classification.

## Project Workflow

1. **Data Loading:** Load the dataset using Pandas.
2. **Data Preprocessing:** Remove the unnecessary `id` column.
3. **Feature Selection:** Select eight relevant numerical features.
4. **Feature Scaling:** Apply StandardScaler to normalize the features.
5. **Train-Test Split:** Split the dataset into training (80%) and testing (20%) sets.
6. **Model Training:** Train three different classification models.
7. **Model Evaluation:** Evaluate the models using accuracy, classification reports, and confusion matrices.

## Machine Learning Models

| Algorithm | Parameters |
|---|---|
| Decision Tree | max_depth = 5 |
| KNN | n_neighbors = 8 |
| Logistic Regression | C = 0.01, solver = liblinear |

## Evaluation Metrics

The models are evaluated using:

- **Accuracy Score:** Measures the overall prediction accuracy.
- **Classification Report:** Includes precision, recall, and F1-score.
- **Confusion Matrix:** Visualizes correct and incorrect predictions.

## Installation

Install the required libraries:

```bash
pip install pandas numpy matplotlib scikit-learn
```

## Usage

1. Clone this repository:

```bash
git clone https://github.com/YOUR-USERNAME/Breast-Cancer-Classification.git
```

2. Navigate to the project directory.

3. Make sure the dataset file is available and update its path in the Python script if necessary.

4. Run the Python script:

```bash
python "Breast Cancer Classification.py"
```

## Project Goal

The main goal of this project is to practice machine learning classification techniques, understand the differences between various algorithms, and evaluate their performance on a breast cancer dataset.

---

**Note:** This project is intended for educational purposes only and is not designed for clinical diagnosis or medical decision-making.
