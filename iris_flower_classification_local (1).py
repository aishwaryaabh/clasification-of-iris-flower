
# Importing Dependencies
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Load and clean dataset (local file)
iris = pd.read_csv("C:\\IRIS.csv")

# Clean column names (standardize)
iris.columns = iris.columns.str.strip().str.lower().str.replace(' ', '_')

# Check for missing values
assert not iris.isnull().values.any(), "Dataset contains missing values!"

# View dataset
print(iris.head())

# Shape of Dataset
print("Dataset shape:", iris.shape)

# Summary Statistics
print(iris.describe())

# Mean by Species
print(iris.groupby('species').mean())

# Scatter Plot
sns.scatterplot(x='sepal_length', y='sepal_width', hue='species', data=iris)
plt.title('Sepal Length vs Sepal Width')
plt.show()

# Line Plot of all features
sns.lineplot(data=iris.drop(['species'], axis=1))
plt.title('Line Plot of Features')
plt.show()

# Histograms
iris.plot.hist(subplots=True, layout=(2,2), figsize=(10, 10), bins=20, edgecolor='black')
plt.suptitle("Histograms of All Features")
plt.show()

# Heatmap of Correlation
#sns.heatmap(iris.corr(), annot=True, cmap='coolwarm')
##plt.show()

# KDE Plot by Species
g = sns.FacetGrid(iris, col='species')
g.map(sns.kdeplot, 'sepal_length')
plt.show()

# Pairplot
sns.pairplot(iris, hue='species')
plt.suptitle("Pairplot of Iris Features", y=1.02)
plt.show()

# Colored Histogram
iris.hist(color='mediumpurple', edgecolor='black', figsize=(10,10))
plt.suptitle("Colored Histograms")
plt.show()

# Correlation styled table
#styled_corr = iris.corr().style.background_gradient(cmap='coolwarm').format(precision=2)
#display(styled_corr)

# Train-Test Split and Modeling
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Features and Labels
X = iris.drop('species', axis=1)
y = iris['species']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model training
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# Classification Report
print("Classification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
conf_matrix = confusion_matrix(y_test, y_pred)
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()
