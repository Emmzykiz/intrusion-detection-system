from sklearn.metrics import classification_report

def evaluate_model(name, model, X_test, y_test):
    predictions = model.predict(X_test)
    print(f"\n=== {name} Evaluation ===")
    print(classification_report(y_test, predictions))

def evaluate_cnn(model, X_test, y_test):
    predictions = (model.predict(X_test) > 0.5).astype("int32")
    print("\n=== CNN Evaluation ===")
    print(classification_report(y_test, predictions))