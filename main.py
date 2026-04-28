from src.data_preprocessing import load_data, preprocess_data
from src.train_model import train
from src.evaluate import evaluate
import joblib

def main():
    # Load data
    df = load_data("data/iris.csv")

    # Preprocess
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)

    # Train
    model = train(X_train, y_train)

    # Save scaler
    joblib.dump(scaler, "models/scaler.pkl")

    # Evaluate
    evaluate(model, X_test, y_test)

if __name__ == "__main__":
    main()