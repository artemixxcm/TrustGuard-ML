import pandas as pd
import matplotlib.pyplot as plt


def generate_feature_importance_chart(model, x_columns):

    importances = model.feature_importances_

    feature_importance = pd.DataFrame({
        "Feature": x_columns,
        "Importance": importances
    })

    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    )

    plt.figure(figsize=(10, 6))

    plt.barh(
        feature_importance["Feature"][:10],
        feature_importance["Importance"][:10]
    )

    plt.title(
        "Importância das Variáveis"
    )

    plt.xlabel("Importância")

    plt.gca().invert_yaxis()

    plt.savefig(
        "reports/figures/feature_importance.png"
    )

    plt.close()