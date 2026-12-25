# Video Game Sales Analysis & Machine Learning

## 1. Project Overview

### 1.1 Background

The video game industry generates large amounts of sales data across different platforms, genres, publishers, and geographic markets. Analyzing this data can help identify market trends, understand factors associated with sales performance, and support data-driven decision-making.

This project explores video game sales data using data cleaning, exploratory data analysis (EDA), statistical analysis, and machine learning techniques. The goal is to identify patterns in global and regional sales and evaluate whether selected game characteristics can help predict global sales.

### 1.2 Research Objectives

The main objectives of this project are:

- Examine video game sales trends across different years, platforms, genres, and publishers.
- Explore relationships between global sales and regional sales.
- Compare sales performance across different game genres and markets.
- Apply statistical methods to investigate relationships and differences in sales.
- Develop machine learning models to predict global video game sales.
- Evaluate model performance and identify potential limitations.

---

## 2. Dataset Description

### 2.1 Data Source

The project uses the Video Game Sales dataset obtained from Kaggle.

The dataset contains information about video games, including their release year, platform, genre, publisher, and sales across different geographic regions.

### 2.2 Dataset Features

The main variables include:

| Variable | Description |
|---|---|
| Rank | Ranking of the video game by sales |
| Name | Video game title |
| Platform | Gaming platform |
| Year | Release year |
| Genre | Video game genre |
| Publisher | Game publisher |
| NA_Sales | Sales in North America |
| EU_Sales | Sales in Europe |
| JP_Sales | Sales in Japan |
| Other_Sales | Sales in other regions |
| Global_Sales | Total global sales |

*Note: Sales values are represented in millions of units.*

### 2.3 Dataset Size

After data cleaning and removing records with missing or invalid global sales values, the dataset contained:

- **16,598 records**
- **11 variables**

The cleaned dataset was used for subsequent exploratory analysis, statistical analysis, and machine learning.

---

## 3. Data Cleaning and Preprocessing

Data cleaning was performed to improve data quality and ensure consistency before analysis.

The main preprocessing steps included:

1. **Column Standardization:** Standardized column names to lowercase and replaced spaces with underscores.
2. **Duplicate Removal:** Identified and removed duplicate records.
3. **Missing Value Handling:** Examined missing values and removed records without essential game names or valid global sales values.
4. **Data Type Conversion:** Converted year and sales variables into appropriate numeric formats.
5. **Data Validation:** Checked for invalid or negative global sales values.
6. **Data Export:** Saved the cleaned dataset as `vgsales_cleaned.csv` for reuse in subsequent analyses.

The cleaned data was stored in the `data/processed/` directory.

---

## 4. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was conducted to understand the structure, distribution, and major patterns in the dataset.

### 4.1 Dataset Overview

Examined the dataset structure, variable types, descriptive statistics, and missing values.

### 4.2 Global Sales Distribution

Analyzed the distribution of global video game sales to understand sales concentration and identify potential outliers.

Visualizations were created using Matplotlib and Seaborn.

### 4.3 Sales by Genre

Compared global sales across different video game genres to explore differences in market performance.

### 4.4 Sales by Platform

Examined sales performance across gaming platforms to identify differences in platform-level sales.

### 4.5 Yearly Sales Trends

Analyzed global sales over time to explore changes in the video game market and identify historical sales trends.

### 4.6 Regional Sales Analysis

Compared sales across North America, Europe, Japan, and other markets to investigate geographic differences in consumer demand.

### 4.7 Correlation Analysis

Examined correlations among numerical sales variables, including regional sales and global sales.

**Key EDA Findings:**

The following findings should be finalized based on the generated visualizations:

- Sales distribution and the presence of high-selling outliers.
- Differences in global sales across genres and platforms.
- Changes in sales patterns over time.
- Differences in regional market contributions.
- Relationships between regional sales and global sales.

---

## 5. Statistical Analysis

Statistical methods were applied to investigate relationships and differences in video game sales.

### 5.1 Descriptive Statistics

Calculated descriptive statistics, including:

- Mean
- Median
- Standard deviation
- Minimum and maximum
- Quartiles

These measures were used to summarize sales distributions and understand variations in the dataset.

### 5.2 Correlation Analysis

Pearson correlation analysis was used to examine linear relationships between numerical sales variables.

The analysis focused on the relationships between regional sales and global sales.

### 5.3 One-Way ANOVA

One-way Analysis of Variance (ANOVA) was used to investigate whether mean global sales differed across video game genres.

- **Null Hypothesis (H₀):** Mean global sales are equal across genres.
- **Alternative Hypothesis (H₁):** At least one genre has a different mean global sales value.

A significance level of 0.05 was used.

### 5.4 Levene's Test

Levene's test was conducted to examine the homogeneity of variance across genre groups.

This test helps assess the equal-variance assumption associated with traditional one-way ANOVA.

### 5.5 Paired T-Test

A paired t-test was used to compare North American and European sales across the same video game records.

- **Null Hypothesis (H₀):** The mean difference between North American and European sales is zero.
- **Alternative Hypothesis (H₁):** The mean difference is not zero.

### 5.6 Confidence Interval

A 95% confidence interval was calculated to estimate the population mean of the selected sales variable.

### 5.7 Statistical Interpretation

Statistical significance was evaluated using p-values, with 0.05 as the significance threshold.

The results were interpreted together with descriptive statistics and visualizations rather than relying on p-values alone.

---

## 6. Machine Learning

Machine learning models were developed to predict global video game sales based on selected game characteristics.

### 6.1 Prediction Objective

The target variable was:

`global_sales`

The following metadata features were selected as predictors:

- Platform
- Genre
- Year
- Publisher

Regional sales variables were excluded from the predictors to avoid target leakage because they directly contribute to total global sales.

### 6.2 Data Preprocessing

The preprocessing pipeline included:

- Handling missing predictor values.
- Encoding categorical variables using One-Hot Encoding.
- Preparing numerical features.
- Splitting the data into training and testing sets.

An 80/20 train-test split was used.

### 6.3 Regression Models

Two regression algorithms were explored:

**Linear Regression**

Used as a baseline model to evaluate linear relationships between game characteristics and global sales.

**Random Forest Regression**

Used to capture potentially nonlinear relationships and interactions among platform, genre, release year, and publisher.

### 6.4 Model Evaluation

Regression performance was evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

The Random Forest Regression model achieved the following results on the test set:

| Evaluation Metric | Result |
|---|---:|
| MAE | 0.5181 |
| RMSE | 1.9310 |
| R² | 0.1125 |

**Interpretation:**

- The MAE of 0.5181 indicates an average absolute prediction error of approximately 0.52 million sales units.
- The RMSE of 1.9310 indicates that larger prediction errors have a considerable influence on the overall error.
- The R² of 0.1125 indicates that the model explains approximately 11.25% of the variation in global sales.

The relatively low R² suggests that platform, genre, release year, and publisher alone have limited predictive power. Other factors, such as marketing, franchise popularity, review scores, and consumer preferences, may also influence sales performance.

### 6.5 Cross-Validation

Cross-validation was used to evaluate model performance across multiple data splits and assess the stability of regression results.

### 6.6 Classification Analysis

A classification experiment was also conducted by converting global sales into two categories based on the median sales value in the training data.

The objective was to classify games into relatively higher-sales and lower-sales groups.

Model performance was examined using classification evaluation metrics and a confusion matrix.

### 6.7 Feature Importance

Random Forest feature importance was examined to identify which selected features contributed most to the model's predictions.

Feature importance represents model-based predictive contribution and should not be interpreted as evidence of causation.

---

## 7. Key Findings and Insights

The project combines exploratory analysis, statistical testing, and machine learning to examine video game sales patterns.

The main analytical areas include:

1. **Market Trends:** Understanding how video game sales vary across years and platforms.
2. **Genre Performance:** Comparing sales distributions and average performance across game genres.
3. **Regional Differences:** Examining differences in sales across geographic markets.
4. **Statistical Relationships:** Using correlation analysis and hypothesis testing to investigate sales relationships and group differences.
5. **Predictive Modeling:** Evaluating the ability of game metadata to predict global sales.

The Random Forest regression results suggest that the selected metadata features provide limited explanatory power for global sales. This highlights the complexity of predicting commercial performance using a relatively small set of product characteristics.

---

## 8. Limitations

Several limitations should be considered:

- The dataset does not include all factors that may influence game sales, such as marketing expenditure, review scores, player engagement, and franchise popularity.
- Historical sales data may not fully represent current video game market conditions.
- Missing values and incomplete records may affect the analysis.
- The regression model's predictive performance is limited by the available features.
- Correlation and feature importance do not establish causal relationships.
- Sales data alone cannot fully explain consumer preferences or purchasing decisions.

---

## 9. Conclusion

This project demonstrates an end-to-end data analysis workflow, including data cleaning, exploratory data analysis, statistical analysis, and machine learning.

Using Python and relevant data science libraries, the project explores video game sales patterns across genres, platforms, years, and geographic markets.

Statistical methods were applied to investigate relationships and differences in sales, while regression and classification models were developed to explore predictive patterns.

The project also demonstrates the importance of data preprocessing, appropriate feature selection, model evaluation, and critical interpretation of analytical results.

Overall, this project strengthened practical skills in:

- Data Cleaning and Data Management
- Exploratory Data Analysis (EDA)
- Descriptive and Inferential Statistics
- Hypothesis Testing
- Data Visualization
- Machine Learning
- Model Evaluation
- Research and Analytical Reporting

---

## 10. Tools and Technologies

| Category | Tools |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Statistical Analysis | SciPy |
| Machine Learning | Scikit-learn |
| Development Environment | Jupyter Notebook |
| Version Control | Git, GitHub |

---

## 11. Project Structure

```text
Video-Game-Sales-Analysis/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_cleaning_and_eda.ipynb
│   ├── 02_statistical_analysis.ipynb
│   └── 03_machine_learning.ipynb
│
├── src/
│   ├── data_cleaning.py
│   ├── eda.py
│   ├── statistical_analysis.py
│   └── model_training.py
│
├── outputs/
│   ├── figures/
│   └── model_results/
│
├── reports/
│   └── final_analysis_report.md
│
├── README.md
└── requirements.txt
```

---

**Project Status:** Completed

**Project Focus:** Data Analysis | Statistical Analysis | Machine Learning | Research Reporting
