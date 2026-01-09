import os
from src.preprocessing import load_and_preprocess_data
from src.model_train import train_random_forest, train_svm
from src.cnn_train import build_and_train_cnn
from src.evaluate import evaluate_model, evaluate_cnn

os.makedirs("models", exist_ok=True)

X_train, y_train, X_test, y_test = load_and_preprocess_data()

rf_model = train_random_forest(X_train, y_train)
evaluate_model("Random Forest", rf_model, X_test, y_test)

svm_model = train_svm(X_train, y_train)
evaluate_model("SVM", svm_model, X_test, y_test)

cnn_model = build_and_train_cnn(X_train, y_train)
evaluate_cnn(cnn_model, X_test, y_test)