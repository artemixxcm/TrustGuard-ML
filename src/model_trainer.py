from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV


def split_features_and_target(df):
    x = df.drop(columns=["Class"])
    y = df["Class"]

    return x, y


def split_train_test_data(x, y):
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return x_train, x_test, y_train, y_test


def train_model(x_train, y_train):

    model = RandomForestClassifier(
        n_estimators=10,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(x_train, y_train)

    return model

def save_model(model, model_path):

    joblib.dump(
        model,
        model_path
    )

    print(f"\nModelo salvo em: {model_path}")

def train_tuned_xgboost_model(x_train, y_train):

    parameters = {
        "n_estimators": [50],
        "max_depth": [3, 5],
        "learning_rate": [0.1]
    }

    base_model = XGBClassifier(
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1
    )

    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=parameters,
        scoring="recall",
        cv=3,
        verbose=1,
        n_jobs=-1
    )

    grid_search.fit(
        x_train,
        y_train
    )

    print("\nMelhores hiperparâmetros:")
    print(grid_search.best_params_)

    return grid_search.best_estimator_