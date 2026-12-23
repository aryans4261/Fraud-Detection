"""Phase1 - load the dataset and split it into train/validation/test sets."""
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/creditcard.csv"
TARGET = "Class" # 0 = genuine, 1 = fraud

def load_data(path = DATA_PATH):
    return pd.read_csv(path)

def split_data(df, seed=42):
    """split into = 60% training, 20%validation, 20% testing
    now the stratify keeps the fraud rate the same in every split
    random_state (seed) makes the split repeatable"""

    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    
    # first split = 60% training, 40% held back
    X_train, X_temp, y_train, y_temp = train_test_split(X,y,test_size=0.4, stratify=y, random_state=seed)
    # second split = split the held back 40% evenly into validation and test
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=seed)

    return X_train, X_val, X_test, y_train, y_val, y_test


    
