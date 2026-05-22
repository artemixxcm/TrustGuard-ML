from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def evaluate_model(model, x_test, y_test):
    predictions = model.predict(x_test)

    print("\nMÉTRICAS DO MODELO")
    print("=" * 40)
    print(f"Acurácia: {accuracy_score(y_test, predictions):.4f}")
    print(f"Precisão: {precision_score(y_test, predictions):.4f}")
    print(f"Recall: {recall_score(y_test, predictions):.4f}")
    print(f"F1-Score: {f1_score(y_test, predictions):.4f}")

    print("\nMatriz de Confusão:")
    print(confusion_matrix(y_test, predictions))