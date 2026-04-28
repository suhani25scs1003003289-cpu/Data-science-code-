import pandas as pd
from sklearn.tree import DecisionTreeClassifier

# Step 1: Create fake hiring dataset
data = {
    "Experience": [2, 5, 3, 8, 6, 1, 4, 7],
    "Gender":     [0, 0, 0, 0, 1, 1, 1, 1],  # 0 = Male, 1 = Female
    "Hired":      [1, 1, 1, 1, 0, 0, 0, 0]   # biased: males hired more
}

df = pd.DataFrame(data)

# Step 2: Train model
X = df[["Experience", "Gender"]]
y = df["Hired"]

model = DecisionTreeClassifier()
model.fit(X, y)

# Step 3: Test candidates (same experience, different gender)
male_candidate = [[5, 0]]     # Male
female_candidate = [[5, 1]]   # Female

print("Male prediction:", model.predict(male_candidate))
print("Female prediction:", model.predict(female_candidate))







































