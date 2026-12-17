import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

PROCESSED_CSV = "results_processed.csv"

order = [
    ("circle_cargo", "reinforced_car"),
    ("circle_cargo", "freight_cargo"),
    ("open_roof", "circle_cargo"),
    ("circle_cargo", "open_roof"),
]

concept_fmt = {
    "circle_cargo": r"\operatorname{circle\_cargo}",
    "reinforced_car": r"\operatorname{reinforced\_car}",
    "freight_cargo": r"\operatorname{freight\_cargo}",
    "open_roof": r"\operatorname{open\_roof}",
}

subfig_labels = ["(a)", "(b)", "(c)", "(d)"]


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
    key = ["out_concept", "corr_pair", "corr"]
    dep = df[df["relation"] == "dependence"].set_index(key)
    ind = df[df["relation"] == "independence"].set_index(key)
    return pd.DataFrame({
        "attr_dep": dep["attribute"],
        "attr_indep": ind["attribute"],
        "acc_mean": dep["test_acc"],
        "acc_std": dep["test_acc_std"],
        "sens_mean": dep["semantics"],
        "sens_std": dep["semantics_std"],
        "indep_mean": ind["semantics"],
        "indep_std": ind["semantics_std"],
        "alg_mean": dep["alg"],
        "alg_std": dep["alg_std"],
    }).reset_index()


def get_groups(curves):
    groups = []
    for dep, indep in order:
        c = curves[(curves["attr_dep"] == dep) & (curves["attr_indep"] == indep)].sort_values("corr")
        print("C:", c["out_concept"].iloc[0])
        print("corr:", (dep, indep))
        print(c)
        groups.append(c)
    return groups


def pair_label(pair):
    return (rf"$\text{{Corr}}(\mbox{{\small ${concept_fmt[pair[0]]}$}}, \ "
            rf"\mbox{{\small ${concept_fmt[pair[1]]}$}})$")


def plot_curves(c, ax):
    dep = concept_fmt[c["attr_dep"].iloc[0]]
    indep = concept_fmt[c["attr_indep"].iloc[0]]

    lines = [
        ("acc", r"Accuracy"),
        ("sens", rf"$\sigma(\neg (\mathsf{{C}} \perp\!\!\!\perp {dep}))$"),
        ("indep", rf"$\sigma(\mathsf{{C}}\perp\!\!\!\perp {indep})$"),
        ("alg", rf"$\sigma(\neg (\mathsf{{C}} \perp\!\!\!\perp {dep}) \land "
                rf"(\mathsf{{C}} \perp\!\!\!\perp {indep}))$"),
    ]

    x = c["corr"]
    for df_label, legend_label in lines:
        mean, std = c[f"{df_label}_mean"], c[f"{df_label}_std"]
        ax.plot(x, mean, marker="o", ms=0, label=legend_label)
        ax.fill_between(x, mean - std, mean + std, alpha=0.2)

    ax.set_ylim(0, 1.01)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_single(groups):
    for c in groups:
        fig, ax = plt.subplots(figsize=(4.2, 2.4))
        plot_curves(c, ax)
        ax.set_xlabel("Correlation")
        ax.legend(fontsize=9, frameon=False)
        fig.tight_layout()
        plt.subplots_adjust(top=0.978, bottom=0.168, left=0.07, right=0.992)
        # plt.savefig(f"{c['attr_dep'].iloc[0]}_{c['attr_indep'].iloc[0]}.pdf")
        plt.show()


def plot_grid(groups, mode="plain"):
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.2), sharey=True)

    for ax, c, sub, pair in zip(axes.flat, groups, subfig_labels, order):
        plot_curves(c, ax)
        ax.set_title(sub, fontsize=11)
        ax.set_xlabel(pair_label(pair) if mode == "pair" else "Correlation")
        ax.legend(fontsize=9, labelspacing=0.2, frameon=False, loc="upper left",
                  bbox_to_anchor=(-0.02, 0.51), handlelength=1.3)

    # y ticks are shared by all panels, so setting them once is enough
    axes[0, 0].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0, 0].set_yticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"])

    # hspace leaves room for the top row's x labels
    plt.subplots_adjust(top=0.945, bottom=0.105, left=0.050, right=0.990,
                        wspace=0.080, hspace=0.550)
    # plt.savefig("all_pairs_2x2.pdf")
    plt.show()
    return fig


def plot_row(groups, mode="plain"):
    fig, axes = plt.subplots(1, 4, figsize=(13, 2.5), sharey=True)

    for ax, c, sub, pair in zip(axes, groups, subfig_labels, order):
        plot_curves(c, ax)
        ax.set_title(sub, fontsize=11)
        ax.set_xlabel(pair_label(pair) if mode == "pair" else "Correlation")
        ax.legend(fontsize=10, frameon=False, loc="upper left",
                  bbox_to_anchor=(-0.02, 0.51), handlelength=1.3)

    plt.subplots_adjust(top=0.918, bottom=0.183, left=0.025, right=0.992, wspace=0.100)
    plt.show()
    return fig


def main():
    styling()
    pd.set_option('display.max_columns', None)
    df = pd.read_csv(PROCESSED_CSV)
    groups = get_groups(to_curves(df))

    plot_single(groups)
    plot_grid(groups, "pair")
    plot_row(groups, "pair")


if __name__ == "__main__":
    main()