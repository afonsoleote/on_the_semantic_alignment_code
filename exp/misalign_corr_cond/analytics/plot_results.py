import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

PROCESSED_CSV = "results_processed.csv"

attr = "circle_cargo"

conditions = {
    "{}": "none",
    "{'freight_cargo': 0}": "neg",
    "{'freight_cargo': 1}": "pos",
}

concept_fmt = {
    "circle_cargo": r"\operatorname{circle\_cargo}",
    "freight_cargo": r"\operatorname{freight\_cargo}",
}

colors = {
    "acc": sns.color_palette("deep")[0],
    "none": sns.color_palette("deep")[2],
    "neg": "#8DD3C1",
    "pos": "#006D2C",
}


def styling():
    sns.set_theme(context='paper', style='ticks', palette='deep',
                  font_scale=1, color_codes=True, rc=None)
    plt.rcParams['text.latex.preamble'] = (
        r"\usepackage{amsmath}\newcommand{\indep}{\mathrel{\perp\!\!\!\perp}}"
    )
    plt.rcParams.update({
        'text.usetex': True,
        'font.family': 'serif',
        'font.size': 11,
        'axes.linewidth': 0.5,
        'axes.labelsize': 11,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'xtick.major.width': 0.2,
        'xtick.major.size': 3,
        'ytick.major.width': 0.2,
        'ytick.major.size': 3,
        'lines.linewidth': 1,
    })


def to_curves(df):
    dep = df[(df["relation"] == "dependence") & (df["attribute"] == attr)]
    curves = {}
    for conditionals, name in conditions.items():
        rows = dep[dep["conditionals"] == conditionals].set_index("corr")
        curves[f"{name}_mean"] = rows["semantics"]
        curves[f"{name}_std"] = rows["semantics_std"]
        curves["acc_mean"] = rows["test_acc"]
        curves["acc_std"] = rows["test_acc_std"]
    return pd.DataFrame(curves).reset_index().sort_values("corr")


def plot_curves(c):
    a = concept_fmt[attr]
    context = concept_fmt["freight_cargo"]

    lines = [
        ("acc", r"Accuracy"),
        ("none", rf"$\sigma(\neg (\mathsf{{C}} \indep {a}))$"),
        ("neg", rf"$\sigma(\neg (\mathsf{{C}} \indep {a} \mid \neg {context}))$"),
        ("pos", rf"$\sigma(\neg (\mathsf{{C}} \indep {a} \mid {context}))$"),
    ]

    x = c["corr"]
    fig, ax = plt.subplots(figsize=(4.2, 2.4))

    for name, legend_label in lines:
        mean, std = c[f"{name}_mean"], c[f"{name}_std"]
        ax.plot(x, mean, color=colors[name], label=legend_label)
        ax.fill_between(x, mean - std, mean + std, color=colors[name], alpha=0.2, linewidth=0)
    ax.set_xlabel(r"$\text{Corr}(\mbox{\small $\operatorname{circle\_cargo}$}, \ "
                  r"\mbox{\small $\operatorname{reinforced\_car}$})$") # \mid \mbox{\small $\operatorname{freight\_cargo}$})$")
    # ax.set_xlabel("Corr(circle_cargo)")
    ax.set_ylim(0, 1.01)
    ax.set_xlim(-0.05, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=11, frameon=False)
    plt.subplots_adjust(top=0.978, bottom=0.183, left=0.07, right=0.992)
    plt.show()
    return fig


def main():
    styling()
    pd.set_option('display.max_columns', None)
    df = pd.read_csv(PROCESSED_CSV)
    curves = to_curves(df)

    print("attribute:", attr)
    print(curves)

    plot_curves(curves)


if __name__ == "__main__":
    main()