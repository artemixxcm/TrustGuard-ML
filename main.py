import pandas as pd
from src.model_trainer import (
    train_tuned_xgboost_model
)
from src.explainability import generate_shap_summary
from src.visualization import generate_feature_importance_chart
from src.config import MODEL_PATH
from src.model_trainer import save_model
from src.data_balancer import balance_dataset
from src.model_evaluator import evaluate_model
from src.config import RAW_DATA_PATH
from src.data_loader import load_data
from src.feature_eng import create_features
from src.model_trainer import (
    split_features_and_target,
    split_train_test_data,
    train_model
)

def main():
    df = load_data(RAW_DATA_PATH)

    print("\nDistribuição das classes:")
    print(df["Class"].value_counts())

    normal_transactions = df[df["Class"] == 0]
    fraud_transactions = df[df["Class"] == 1]

    print("\nTransações normais:", len(normal_transactions))
    print("Transações fraudulentas:", len(fraud_transactions))

    
    # Feature Engineering
    df = create_features(df)

    df = balance_dataset(df)
    print("\nDataset balanceado:")
    print(df["Class"].value_counts())

    print("\nNovas features criadas:")
    print(
        df[
            [
                "hour",
                "night_transaction",
                "amount_log",
                "high_amount"
            ]
        ].head()
    )
   
    x, y = split_features_and_target(df)
    
    x_train, x_test, y_train, y_test = split_train_test_data(x, y)
   
    model = train_tuned_xgboost_model(
    x_train,
    y_train
)
    
    generate_feature_importance_chart(
    model,
    x.columns
)  
    generate_shap_summary(
    model,
    x_train
)
    print("X treino:", x_train.shape)
    print("X teste:", x_test.shape)
    print("Y treino:", y_train.shape)
    print("Y teste:", y_test.shape)    
    
    evaluate_model(
    model,
    x_test,
    y_test
)
    save_model(
    model,
    MODEL_PATH
)
    predictions = model.predict(x_test)

    print("\nQuantidade de previsões por classe:")
    print(pd.Series(predictions).value_counts())

   

if __name__ == "__main__":
    main()

