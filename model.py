import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = r"C:\Users\user\Desktop\FDP\Titanic_Dataset\Titanic-Dataset-cleaned.csv"
MODEL_PATH = r"C:\Users\user\Desktop\FDP\Titanic_Dataset\titanic_model.pkl"


def train_titanic_model(data_path: str = DATA_PATH, model_path: str = MODEL_PATH):
    df = pd.read_csv(data_path)

    # Keep only useful features for survival prediction
    df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"], errors="ignore")

    # Convert categorical columns to numeric format
    df["Sex"] = df["Sex"].astype(str).str.strip().str.lower().map({"male": 0, "female": 1}).fillna(2)
    df["Embarked"] = df["Embarked"].astype(str).str.strip().str.upper().map({"C": 0, "Q": 1, "S": 2}).fillna(3)

    X = df.drop(columns=["Survived"])
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "DecisionTree": DecisionTreeClassifier(random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(kernel="rbf", random_state=42),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }

    best_model = None
    best_accuracy = -1.0

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        print(f"\n{name} Accuracy: {acc:.4f}")
        print("Classification Report:\n", classification_report(y_test, y_pred))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model

    print(f"\nBest model: {max(models, key=lambda name: accuracy_score(models[name].predict(X_test), y_test))}")
    print(f"Best accuracy: {best_accuracy:.4f}")

    if best_model is None:
        raise ValueError("No model was trained successfully.")

    joblib.dump(best_model, model_path)
    print(f"\nBest model saved to: {model_path}")

    return best_model


if __name__ == "__main__":
    train_titanic_model()
