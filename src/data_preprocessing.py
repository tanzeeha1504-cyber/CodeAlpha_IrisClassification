import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess_data(df):
    # Drop unnecessary column
    df = df.drop("Id", axis=1)

    # Convert text labels → numbers
    le = LabelEncoder()
    df["Species"] = le.fit_transform(df["Species"])

    # Split features & label
    X = df.drop("Species", axis=1)
    y = df["Species"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler