import shap
import matplotlib.pyplot as plt


def generate_shap_summary(model, x_train):

    sample = x_train.sample(
        n=min(500, len(x_train)),
        random_state=42
    )

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(sample)

    shap.summary_plot(
        shap_values,
        sample,
        show=False
    )

    plt.savefig(
        "reports/figures/shap_summary.png",
        bbox_inches="tight"
    )

    plt.close()