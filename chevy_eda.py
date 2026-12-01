#%%
import pandas as pd

#%%
df = pd.read_csv("vehicles.csv")

# filtering data to just chevy makes
# %%
df_chevy = df[df["make"] == "Chevrolet"]

#%%
columns_to_keep = ["year", "displ", "cylinders", "drive", "trany", "VClass", "fuelType1", "model", "comb08"]
df_chevy = df_chevy[columns_to_keep].copy()

# %%
# Dataset dimensions
print(df_chevy.shape)

# Column information
print(df_chevy.info())

# Descriptive statistics
print(df_chevy.describe())

# First few rows
print(df_chevy.head())
# %%
df_chevy = df_chevy.dropna().reset_index(drop=True)
# %%
print(df_chevy.info())
# %%
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8,5))
sns.histplot(df_chevy["comb08"], bins=30, kde=True)

plt.title("Distribution of Combined MPG")
plt.xlabel("Combined MPG")
plt.ylabel("Frequency")

plt.show()
# %%
numerical_features = ["year", "displ", "cylinders"]

for col in numerical_features:

    plt.figure(figsize=(7,4))

    sns.histplot(df_chevy[col], bins=25, kde=True)

    plt.title(f"Distribution of {col}")
    plt.show()
# %%
categorical_features = [
    "drive",
    "trany",
    "VClass",
    "fuelType1"
]

for col in categorical_features:

    print("\n", col)

    print(df_chevy[col].value_counts())

    plt.figure(figsize=(9,4))

    df_chevy[col].value_counts().plot(kind="bar")

    plt.title(f"Distribution of {col}")
    plt.xticks(rotation=45)

    plt.show()
# %%
numerical_features = ["year", "displ", "cylinders"]

for col in numerical_features:

    plt.figure(figsize=(7,5))

    sns.scatterplot(
        data=df_chevy,
        x=col,
        y="comb08"
    )

    plt.title(f"{col} vs Combined MPG")

    plt.show()
# %%
corr = df_chevy[
    ["comb08", "year", "displ", "cylinders"]
].corr()

plt.figure(figsize=(7,5))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Matrix")

plt.show()
# %%
for col in ["comb08", "year", "displ", "cylinders"]:

    plt.figure(figsize=(7,4))

    sns.boxplot(x=df_chevy[col])

    plt.title(f"Outlier Analysis: {col}")

    plt.show()
# %%
