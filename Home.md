# Predicting Sleep Disorders Based on Sleep and Lifestyle Study

Elliston Howells and Ellen Pan

# 1 Abstract

Insufficient sleep is an ongoing issue for many adults, and the tiredness and exhaustion that many experience can commonly be a result of a sleep disorder. We will perform exploratory data analysis on a Sleep & Lifestyle Study dataset to find correlations between features such as age, quality of sleep, stress level, body mass index (BMI), among others, and the presence of common sleep disorders. To identify such trends, we will use the following techniques:

- Logistic Regression, which will be used to quickly predict the presence of a sleep disorder in an easily interpretable manner.
- Random Forest and Gradient Boosting, to improve accuracy in capturing non-linear relationships and to gain more insight into specific sleep disorders (i.e. determining what causes a person to develop sleep apnea versus insomnia).

By comparing the performance of the logistic regression with more complex ensemble methods using an ROC curve and misclassification rates, we will be able to validate our findings and ensure that our results are both accurate and explainable. Together, these techniques will give a clearer picture of how one’s lifestyle habits influence sleep health, potentially offering a framework for preventative behavioral changes.

# 2 Introduction

## 2.1 Background

While many adults experience persistent fatigue, the distinction between a lack of sleep and a clinical sleep disorder is often difficult to discern. This lack of awareness is underscored by the fact that the vast majority (80%) of obstructive sleep apnea cases remain undiagnosed, per the American Academy of Sleep Medicine. Clinical outcomes in sleep medicine are typically driven by a combination of physiological factors, including cardiovascular metrics and BMI, alongside lifestyle variables such as occupation and daily activity level. This study seeks to evaluate the relationship between two common sleep disorders and biobehavioral data. 
The disorders being explored are sleep apnea and insomnia. Sleep apnea is defined by the National Heart, Lung, and Blood Institute as “a common condition that occurs when your breathing stops and restarts many times while you sleep” (NHLBI) and it carries a risk of stroke, heart attack, and other serious health implications. Furthermore, the Cleveland Clinic describes insomnia as “a sleep disorder that makes it hard to fall asleep or stay asleep throughout the night.” Roughly 1 in 3 adults worldwide experience insomnia symptoms, but only 10% have chronic insomnia, lasting for three months or more (Cleveland Clinic). 
While clinical definitions provide a baseline for diagnosis, the subjective nature of fatigue or tiredness can hide the underlying severity of these conditions. By determining which physiological and behavioral markers most accurately signal the transition from general exhaustion to a diagnosed sleep disorder, we can use several machine learning techniques to predict whether an individual has sleep apnea, insomnia, or neither.

## 2.2 Problem Statement

Our goal is to develop models that accurately predict whether an individual has sleep apnea, insomnia, or neither based on a series of biological factors and lifestyle choices.

# 3 Data

## 3.1 Dataset Description

The dataset used is entitled “Sleep and Lifestyle Study” and was obtained from Kaggle. No source for the data was provided, but it contains 374 records with 78 individuals diagnosed with sleep apnea, 77 with insomnia, and 219 without any recorded sleep disorder. Features such as gender, age, occupation, sleep duration and quality, physical activity level, stress level, BMI category, heart rate, daily steps, and blood pressure were leveraged to predict the presence and type of sleep disorder for each individual.

## 3.2 Preprocessing

The dataset required several measures to ensure that it was suitable for our models. Out of the thirteen columns in the dataset, only seven contained useful numeric values. We began by splitting the individuals’ blood pressure into systolic and diastolic values, which represent artery pressure during contractions and pressure when the heart relaxes between beats, respectively. Additionally, values in the BMI column needed to be corrected, as a body-mass index between 18.5 and 24.9 was represented as “Normal” in some cases and “Normal Weight” in others. Because our goal was to predict only the presence of a sleep disorder using logistic regression then later predict between all three possible target values through the use of ensemble learning methods, we saved the sleep disorder column as a separate variable before dropping it and creating a new column labeled “Has Disorder” containing binary values. Lastly, one-hot encoding was utilized to convert remaining categorical data into a binary format. The first level of dummies, along with the initial column for blood pressure and person_id, were then dropped from the dataset. 
Due to the small size of the dataset, a train-test split of 67/33 was used to maintain an adequate amount of records in the test set and prevent overfitting. Once the split was established, features were scaled using min-max normalization. Columns that contained non-binary data were identified and regularized using their respective minimum and maximum values found in the training set. This ensured that all values in the dataset fall within a range of zero to one, while also preventing data leakage that would occur if models were previously exposed to any test set statistics during training.

# 4 Modeling Techniques

## 4.1 Logistic Regression
	
Logistic regression was selected as our first model due to its simplicity and interpretability. A model was first trained using all features, as well as an intercept column to act as our bias term. This basic model was determined to be overfit and contained several features with no correlation to the target variable, so the next step was to find which features were the most strongly correlated with sleep disorders. Using domain relevance and correlation magnitudes shown in Figure 1, we found that an overweight BMI, blood pressure (both values), age, heart rate, sleep duration and quality, and an occupation of nurse had the strongest correlations while remaining contextually linked to the development of a sleep disorder. In other words, some occupations such as sales representatives and doctors also had strong correlations with sleep disorders, but these were likely driven by patterns specific to this data rather than a meaningful physiological or behavioral relationship. 

<img width="50%" alt="correlations" src="https://github.com/user-attachments/assets/279192d3-1b7d-41ed-8b95-2c19ed460197" />

**Figure 1**: Correlation matrix between features using binary “Has Disorder” target.

Additionally, diastolic blood pressure was chosen to be included in the model over systolic blood pressure due to its slightly higher correlation with the target variable. Including both measures was avoided to reduce multicollinearity, as the two measures are inherently related and would contribute redundant information to the model. It is also important to note that although sleep duration and quality are also highly correlated with each other, both features were kept due to their individual correlations with sleep disorders. A second logistic regression model was then trained on the chosen subset of features, which provided better results.

## 4.2 Random Forest

We then chose to implement a random forest model, which involved re-introducing the dropped “Sleep Disorder” column from the dataset. This means that the target variable is now ternary, containing three possible values: sleep apnea, insomnia, or no sleep disorder. Random forest works well because it combines predictions from multiple decision trees using bootstrap aggregating (bagging), which trains each tree on a different subset of the data. This decorrelates the individual trees in the random forest, reducing variance when we average the trees. Again creating a basic model using all features, we used those results to determine that the best number of features to use is ten, as anything higher would lead to overfitting and fewer features led to an underfit model. Using a subset of features makes the model easier to interpret and more applicable to a wider variety of scenarios.
	
<img width="50%" alt="featureimportance" src="https://github.com/user-attachments/assets/c5f186de-1cb4-4f07-aba7-29efba060386" />

**Figure 2**: Feature importance list for random forest model.

Through iterative testing, we refined the model and obtained the best results using 1000 estimators, a maximum of 10 features, maximum depth of 4, and a minimum of 13 samples per leaf. Using many shallow trees ensured that the ensemble did not memorize too much training noise, and Figure 2 shows that physiological factors such as a high BMI and blood pressure played the most important role in categorizing sleep disorders. By identifying these predictors using a feature importance list, we gained a better understanding of the data than in the initial logistic regression. We observed that lifestyle factors such as daily steps and most occupations held little predictive power compared to the previously mentioned features.

## 4.3 Gradient Boosting Classifier
	
We implemented a gradient boosting classification model to determine whether this
method would be better at predicting what sleep disorder a person may or may not have over our random forest model. Unlike the random forest, the gradient boosting model (GBM) for classifiers will build models sequentially improving from the previous ones that were built. We decided to conduct a grid search in order to find the best hyperparameters on the training data.
We first began with looking at the number of trees in the training data, and compared it to the log loss that it would bring using GBM. We crafted a basic model with 200 trees, a max_depth of 10, min_samples_leaf of 2, and a subsample of 1. These hyperparameters were chosen arbitrarily to establish a baseline performance and observe how the log loss changed over time (Figure 3). We then graphed the log loss of the model based on the number of trees, which gave us a clear starting point for our hyperparameter tuning. As shown in Figure 3, the optimal number of trees was determined to be around 25, and this was used in conjunction with a grid search to define the most favorable values for the rest of the hyperparameters.

<img width="50%" alt="numtrees" src="https://github.com/user-attachments/assets/ddb86614-54fe-4fd3-9fa2-efa4cb799dc4" />

**Figure 3**: Number of trees vs. log loss in gradient boosting model.

From the grid search, which evaluated each hyperparameter combination using 5-fold cross-validation, we determined that the optimal values for the hyperparameters are as follows: 25 trees, maximum depth of 2, minimum 2 samples per leaf, subsample of 1, and a learning rate of 0.05. This configuration works well for our small dataset and allows for quick training while mitigating overfitting. Though the approach is conservative, a lower learning rate and limited number of trees ensured that the model prioritized gradual learning over our limited number of records. 

# 5 Results

In order to interpret the performance between the three models, we compared the misclassification rates for the test set from the logistic regression, random forest, and gradient boosting models. As shown in Figure 4, logistic regression clearly outperformed the other two models. However, it is important to note that the former model used a binary target of either having a sleep disorder or not, while the latter used a ternary target to classify whether an individual had either specific disorder. This means that though logistic regression had the lowest misclassification rate, it also had a simpler task than distinguishing types of disorders. Its performance is further indicated in Figure 5, which shows the Receiver Operating Characteristic curve (ROC curve). The logistic regression model had an area under the curve of 0.95, which means that it had a very high probability of discriminating a true positive from a false positive.

<img width="50%" alt="misclassrates" src="https://github.com/user-attachments/assets/7e5bbbc8-d552-434d-b491-f1d93a316629" />

**Figure 4**: Misclassification rates of logistic regression, random forest, and gradient boosting models.

<img width="50%" alt="roc" src="https://github.com/user-attachments/assets/d28b776b-1ff9-49b2-af27-3e66b0ba3b27" />

**Figure 5**: Receiver Operating Characteristic (ROC) curve for logistic regression.

The gradient boosting classifier had the highest misclassification rate, being outperformed by the random forest by 2.42%. Interestingly, by tuning the gradient boosting model, the misclassification rate rose from 9.7% to 12.1%. This is due to the idea that the grid search tunes hyperparameters to obtain the best cross-validation accuracy, which was found to be an average of 93% (meaning an average misclassification rate of 7% across the 5 folds). The dataset is small enough that a lucky cross-validation fold can drastically improve model accuracy, while an unlucky test split inflates the misclassification rate.
To further evaluate our models’ performances, we generated confusion matrices for each model, shown in Figure 6. The matrix for logistic regression uses a label of 0 for no disorder and 1 for having a disorder, while the other two use 0 to indicate insomnia, 1 for no disorder, and 2 for sleep apnea. The matrices indicate that all three models performed very well when detecting whether an individual has a sleep disorder. However, between the random forest and gradient boosting model, they both struggled to differentiate between sleep apnea and insomnia due to overlapping causes and symptoms.

<img width="50%" alt="confusiontables" src="https://github.com/user-attachments/assets/c1025414-5eaa-47e5-baf0-3cd776a9bd9c" />

**Figure 6:** Confusion matrices for each model.

# 6 Discussion

All three of the models we used (logistic regression, random forest, and gradient boosting classifier) performed well in predicting if a person does not have a sleeping disorder, such that each of these models could be used in sleep clinics. The model can be specifically utilized in regards to rejecting a hypothesis of having a disorder and help specialists confirm the absence of disorders. In a clinical setting, a false negative is generally more costly than a false positive. As a result, future work should prioritize maximizing recall rather than just accuracy. This distinction is especially important when moving beyond detection to diagnosis, where our models currently struggle to predict the specific type of disorder one may have. If we were to use a model to predict a sleep disorder type, random forests would have the best accuracy based on this dataset. Because the dataset is relatively small, a model like a gradient boosting classifier would capture a lot of noise, and likely overfit the data creating a higher misclassification rate. 
Given that logistic regression demonstrated high accuracy in binary detection, we propose the use of a hybrid model for future testing. In this framework, logistic regression would serve as an initial screening tool to determine the presence of a disorder, while a random forest or gradient boosting model would be used as a secondary diagnostic step to differentiate between insomnia and sleep apnea. While we initially aimed to create a single, robust model to categorize all three target variables with high accuracy, the complexity of the ternary target would require either a larger dataset or a multi-staged modeling approach.
If we were able to apply these models to similar data sets in the real world, we would also look into other crucial factors that may impact a person’s sleep health, such as caffeine intake and alcohol consumption. In addition, some factors such as occupation had a very low correlation with determining sleep disorders, so when applying these models, we can build a dataset without these features and compare more significant pieces to improve accuracy in the future. 


# 7 References
Imran, A. (2026, March 27). _Sleep & Lifestyle Study_. Kaggle. https://www.kaggle.com/datasets/ayeshaimran1619/sleep-and-lifestyle-study

_National Indicator Report Details Importance of OSA Diagnosis, Treatment_. American Academy of Sleep Medicine. (2023, April 4). https://aasm.org/new-national-indicator-report-details-importance-prompt-sleep-apnea-diagnosis-treatment/

U.S. Department of Health and Human Services. (2025, January 9). _What is Sleep Apnea?_. National Heart Lung and Blood Institute. https://www.nhlbi.nih.gov/health/sleep-apnea

_What Can Fix Insomnia?_. Cleveland Clinic. (2026, January 6). https://my.clevelandclinic.org/health/diseases/12119-insomnia

