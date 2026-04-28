from sklearn.neighbors import KNeighborsClassifier
import joblib

def train(X_train, y_train):
    model = KNeighborsClassifier(n_neighbors=3)
    model.fit(X_train, y_train)

    # Save model only
    joblib.dump(model, "models/knn_model.pkl")

    return model