"""Phase 1"""
from src.data_prep import load_data, split_data
df = load_data()

print("Shape (rows, columns):", df.shape)
print("\nClass counts:\n", df["Class"].value_counts())
print("\nClass share:\n", df["Class"].value_counts(normalize=True))
print("\nMissing values in total:", df.isnull().sum().sum())
print("\nTime and Amount summary:\n", df[["Time", "Amount"]].describe())

# accuracy of a "model" that always say genuine
print("Accuracy of always predicting genuine:", (df["Class"] == 0).mean())


X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
print("\nSplit sizes (train, val, test):", len(X_train), len(X_val), len(X_test))
print("Fraud rate in each split:", y_train.mean(), y_val.mean(), y_test.mean())