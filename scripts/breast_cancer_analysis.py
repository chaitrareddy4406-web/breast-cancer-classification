from sklearn.datasets import load_breast_cancer
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
cancer = load_breast_cancer()

df = pd.DataFrame(cancer.data, columns=cancer.feature_names)
df["diagnosis"] = cancer.target

# Separate groups
malignant = df[df["diagnosis"] == 0]
benign = df[df["diagnosis"] == 1]

# Calculate differences
difference = malignant.mean() - benign.mean()
difference = difference.drop("diagnosis")

# Top 10 features
top10 = difference.abs().sort_values(ascending=False).head(10)

# Plot
plt.figure(figsize=(10,6))
top10.sort_values().plot(kind="barh")

plt.title("Top 10 Features Differentiating Malignant and Benign Tumors")
plt.xlabel("Difference in Mean Value")
plt.tight_layout()

plt.show()