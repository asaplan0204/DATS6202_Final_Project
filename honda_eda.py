#%%
import pandas as pd

#%%
df = pd.read_csv("vehicles.csv")

# filtering data to just honda makes
# %%
df_honda = df[df["make"] == "Honda"]

#%%
columns_to_keep = ["year", "displ", "cylinders", "drive", "trany", "VClass", "fuelType1", "model", "comb08"]
df_honda = df_honda[columns_to_keep].copy()

# %%
# Dataset dimensions
print(df_honda.shape)

# Column information
print(df_honda.info())

# Descriptive statistics
print(df_honda.describe())

# First few rows
print(df_honda.head())
# %%
df_honda = df_honda.dropna().reset_index(drop=True)
# %%
print(df_honda.info())
# %%
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8,5))
sns.histplot(df_honda["comb08"], bins=30, kde=True)

plt.title("Distribution of Combined MPG")
plt.xlabel("Combined MPG")
plt.ylabel("Frequency")

plt.show()
# %%
numerical_features = ["year", "displ", "cylinders"]

for col in numerical_features:

    plt.figure(figsize=(7,4))

    sns.histplot(df_honda[col], bins=25, kde=True)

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

    print(df_honda[col].value_counts())

    plt.figure(figsize=(9,4))

    df_honda[col].value_counts().plot(kind="bar")

    plt.title(f"Distribution of {col}")
    plt.xticks(rotation=45)

    plt.show()
# %%
numerical_features = ["year", "displ", "cylinders"]

for col in numerical_features:

    plt.figure(figsize=(7,5))

    sns.scatterplot(
        data=df_honda,
        x=col,
        y="comb08"
    )

    plt.title(f"{col} vs Combined MPG")

    plt.show()
# %%
corr = df_honda[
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

    sns.boxplot(x=df_honda[col])

    plt.title(f"Outlier Analysis: {col}")

    plt.show()
# %%
