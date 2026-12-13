import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
from matplotlib.transforms import ScaledTranslation

INPUT_CSV = "results_processed.csv"

# Panel order follows this dict; models in the CSV but not here go at the end.
MODEL_NAMES = {
    "type_a": r"$f_A$",
    "type_b": r"$f_B$",
    "type_c": r"$f_C$",
    "class_id": r"$f_{GTSRB}$",
    "species": r"$f_{CUB}$",
    "attractive": r"$f_{CelebA}$",
    "income": r"$f_{Adult}$",
}

CONCEPT_NAMES = {
    # XTRAINS
    "FreightWagon": r"$\mathsf{\exists has.FreightWagon}$",
    "WarTrain": r"$\mathsf{WarTrain}$",
    "EmptyTrain": r"$\mathsf{EmptyTrain}$",
    "ReinforcedCar": r"$\mathsf{\exists has.ReinforcedCar}$",
    "PassengerTrain": r"$\mathsf{PassengerTrain}$",
    "LongTrain": r"$\mathsf{LongTrain}$",
    "FreightTrain": r"$\mathsf{FreightTrain}$",
    "LongWagon": r"$\mathsf{\exists has.LongWagon}$",
    "RuralTrain": r"$\mathsf{RuralTrain}$",
    "MixedTrain": r"$\mathsf{MixedTrain}$",
    "OpenRoofCar": r"$\mathsf{\exists has.OpenRoofCar}$",

    # GTSRB
    'Symbol': r"$\mathsf{\exists hasSymbol.\top}$",
    'Black_Symbol': r"$\mathsf{\exists hasSymbol.Black}$",
    'Symbol_Speed80': r"$\mathsf{\exists hasSymbol.Speed80}$",
    'Red_Ground': r"$\mathsf{\exists hasGround.Red}$",
    'White_Ground': r"$\mathsf{\exists hasGround.White}$",
    'Black_Bar': r"$\mathsf{\exists hasBar.Black}$",
    'Post': r"$\mathsf{Pole}$",

    # CUB
    'attr_4': r"$\mathsf{\exists hasBillShape.Needle}$",
    'attr_5': r"$\mathsf{\exists hasBillShape.Hooked}$",
    'attr_104': r"$\mathsf{\exists hasHeadPattern.Striped}$",
    'attr_112': r"$\mathsf{\exists hasBreastColor.Yellow}$",
    'attr_134': r"$\mathsf{\exists hasThroatColor.Red}$",
    'attr_148': r"$\mathsf{\exists hasEyeColor.Red}$",
    'attr_198': r"$\mathsf{\exists hasBellyColor.Blue}$",
    'attr_204': r"$\mathsf{\exists hasBellyColor.Yellow}$",
    'attr_226': r"$\mathsf{\exists hasShape.DuckLike}$",
    'attr_306': r"$\mathsf{\exists hasCrownColor.White}$",
    'attr_307': r"$\mathsf{\exists hasCrownColor.Red}$",

    # Celeba
    'Bald': r"$\mathsf{\exists hasHair.\top}$",
    'Bangs': r"$\mathsf{\exists hasHairStyle.Bangs}$",
    'Blond_Hair': r"$\mathsf{\exists hasHairColor.Blond}$",
    'Brown_Hair': r"$\mathsf{\exists hasHairColor.Brown}$",
    'Black_Hair': r"$\mathsf{\exists hasHairColor.Black}$",
    'Mustache': r"$\mathsf{\exists hasBeard.Mustache}$",
    'Eyeglasses': r"$\mathsf{\exists has.Eyeglasses}$",
    'Male': r"$\mathsf{Male}$",
    'Bushy_Eyebrows': r"$\mathsf{\exists hasEyebrow.Bushy}$",



    # Adult
    'c_advanced_credential': r'$\mathsf{AdvancedCredential}$',
    'c_married_man': r'$\mathsf{MarriedMan}$',
    'c_demographic_majority': r'$\mathsf{DemographicMajority}$',
    'c_investment_activity': r'$\mathsf{InvestmentActivity}$',
    'c_prime_working': r'$\mathsf{CareerPeak}$',
    'c_odd_age': r'$\mathsf{OddAge}$',

}

ACC_COLOR = sns.color_palette("deep")[0]
ALIGN_COLOR = sns.color_palette("deep")[1]
PANEL_BG = "none" # "#eaeae6"
BAR_WIDTH = 0.4
GROUP_SPACING = 1.0
ERROR_KW = dict(lw=0.15, capsize=1.0, capthick=0.15, ecolor="black")
CONCEPT_LABEL_SIZE = 7
LABEL_ROTATION = 50


ACC_YLIM = (0.5, 1.01)
ALIGN_YLIM = (0.0, 1.02)

TICK_FMT = "%.1f"
BOTTOM_TICK_UP_PT = 0

SHOW_GRID = False
GRID_COLOR = "white"
GRID_LW = 0.4
GRID_LEVELS = 5

LETTER_SIZE = 9
KEY_SIZE = 7
KEY_LINE_PT = 7
KEY_X_FRAC = 0.06
KEY_TOP_PT = 14


KEY_POS = {
    "type_a":     (0.03, 14),
    "type_b":     (0.03, 14),
    "type_c":     (0.06, 14),
    "class_id":   (-0.1, 14),
    "species":    (0.08, 14),
    "attractive": (0.08, 14),
    "income":     (0.06, 14),
}


def styling():
    sns.set_theme(context="paper", style="ticks", palette="deep",
                  font_scale=1, color_codes=True)
    plt.rcParams.update({
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Times"],
        "text.latex.preamble": r"\usepackage{mathptmx}",
        "font.size": 13,
        "axes.linewidth": 0.5,
        "axes.labelsize": 13,
        "xtick.labelsize": 15,
        "ytick.labelsize": 7,
        "xtick.major.width": 0.2,
        "xtick.major.size": 3,
        "ytick.major.width": 0.2,
        "ytick.major.size": 3,
        "lines.linewidth": 0.8,
    })


def tex_escape(s):
    return s.replace("_", r"\_")


def concept_label(c):
    return CONCEPT_NAMES.get(c, tex_escape(c))


def model_title(m):
    return MODEL_NAMES.get(m, tex_escape(m))


def summarize(df):
    df = df.rename(columns=lambda c: c.replace(" ", ""))
    df[["accuracy_std", "alignment_std"]] = df[["accuracy_std", "alignment_std"]].fillna(0.0)

    present = list(dict.fromkeys(df["model_cfg"]))
    order = [m for m in MODEL_NAMES if m in present] + [m for m in present if m not in MODEL_NAMES]

    position = {c: i for i, c in enumerate(CONCEPT_NAMES)}

    data = {}
    for model in order:
        sub = df[df["model_cfg"] == model]
        sub = sub.sort_values("out_concept",
                              key=lambda col: col.map(position).fillna(len(position)),
                              kind="stable")
        data[model] = {
            "concepts": sub["out_concept"].tolist(),
            "acc_mean": sub["accuracy"].to_numpy(),
            "acc_std": sub["accuracy_std"].to_numpy(),
            "alignment_mean": sub["alignment"].to_numpy(),
            "alignment_std": sub["alignment_std"].to_numpy(),
        }
    return data


def draw_bars(ax1, ax2, model_data):
    concepts = model_data["concepts"]
    x = np.arange(len(concepts)) * GROUP_SPACING

    for spine in ["top", "left", "right", "bottom"]:
        ax1.spines[spine].set_visible(False)
        ax2.spines[spine].set_visible(False)
    ax1.set_facecolor(PANEL_BG)

    ax1.bar(
        x - BAR_WIDTH / 2, model_data["acc_mean"], BAR_WIDTH,
        color=ACC_COLOR, linewidth=0, zorder=3,
        yerr=model_data["acc_std"], error_kw=ERROR_KW,
    )
    ax2.bar(
        x + BAR_WIDTH / 2, model_data["alignment_mean"], BAR_WIDTH,
        color=ALIGN_COLOR, linewidth=0, zorder=3,
        yerr=model_data["alignment_std"], error_kw=ERROR_KW,
    )

    ax1.set_xticks(x)
    ax1.set_xlim(x[0] - 0.6, x[-1] + 0.6)
    ax1.set_ylim(*ACC_YLIM)
    ax2.set_ylim(*ALIGN_YLIM)
    # ax1.set_yticks([0.5, 0.75, 1.0])
    # ax2.set_yticks([0.0, 0.5, 1.0])
    ax1.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], [0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax1.yaxis.set_major_formatter(FormatStrFormatter(TICK_FMT))
    ax2.yaxis.set_major_formatter(FormatStrFormatter(TICK_FMT))
    ax1.yaxis.grid(True, color="0.9", linewidth=0.2)
    ax1.set_axisbelow(True)
    if SHOW_GRID:
        for y in np.linspace(ACC_YLIM[0], 1.0, GRID_LEVELS)[:-1]:
            ax1.axhline(y, color=GRID_COLOR, linewidth=GRID_LW, zorder=0.5)

    ax1.tick_params(axis="x", length=0, pad=3)
    return concepts


def label_with_names(ax1, concepts, model=None):
    ax1.set_xticklabels([concept_label(c) for c in concepts],
                        rotation=LABEL_ROTATION, ha="right", rotation_mode="anchor",
                        fontsize=CONCEPT_LABEL_SIZE)


def label_with_letters(ax1, concepts, model=None):
    letters = [chr(ord("a") + j) for j in range(len(concepts))]
    ax1.set_xticklabels(letters, rotation=0, fontsize=LETTER_SIZE)

    x_frac, y_pt = KEY_POS.get(model, (None, None))
    x_frac = KEY_X_FRAC if x_frac is None else x_frac
    y_pt = KEY_TOP_PT if y_pt is None else y_pt
    key = "\n".join(rf"{letter} -- {concept_label(c)}" for letter, c in zip(letters, concepts))
    ax1.annotate(
        key,
        xy=(x_frac, 0), xycoords="axes fraction",
        xytext=(0, -y_pt), textcoords="offset points",
        ha="left", va="top", multialignment="left",
        linespacing=KEY_LINE_PT / KEY_SIZE, fontsize=KEY_SIZE, annotation_clip=False,
    )


def draw_legend(fig, loc="lower center", anchor=(0.5, -0.05), ncol=2, fontsize=15):
    metric_handles = [
        Patch(facecolor=ACC_COLOR, label="Accuracy"),
        Patch(facecolor=ALIGN_COLOR, label="Alignment"),
    ]
    fig.legend(
        handles=metric_handles, loc=loc, bbox_to_anchor=anchor,
        ncol=ncol, frameon=False, fontsize=fontsize, handlelength=1.2, columnspacing=1.5,
    )


def make_panels(data, figsize, label_fn, legend_kw=None):
    models = list(data.keys())
    sizes = [len(data[m]["concepts"]) for m in models]

    fig, axes = plt.subplots(
        1, len(models), figsize=figsize,
        gridspec_kw=dict(width_ratios=sizes),
    )
    axes = np.atleast_1d(axes)
    n = len(models)

    for i, (ax1, model) in enumerate(zip(axes, models)):
        ax2 = ax1.twinx()
        ax1.set_title(model_title(model), size=12, pad=5)
        concepts = draw_bars(ax1, ax2, data[model])
        label_fn(ax1, concepts, model)

        if i == 0:
            ax1.tick_params(axis="y", left=True, labelleft=True, colors=ACC_COLOR, length=0, pad=2)
        else:
            ax1.tick_params(axis="y", left=False, labelleft=False)

        if i == n - 1:
            last_ax2 = ax2
            ax2.tick_params(axis="y", right=True, labelright=True, colors=ALIGN_COLOR, length=0, pad=2)
        else:
            ax2.tick_params(axis="y", right=False, labelright=False)

    lift = ScaledTranslation(0, BOTTOM_TICK_UP_PT / 72, fig.dpi_scale_trans)
    for ax in (axes[0], last_ax2):
        lowest = ax.get_yticklabels()[0]
        lowest.set_transform(lowest.get_transform() + lift)

    draw_legend(fig, **(legend_kw or {}))
    return fig


def plot_all(data):
    make_panels(data, figsize=(9, 2.2), label_fn=label_with_names, legend_kw=dict(loc="lower center", anchor=(0.5, -0.04), ncol=2, fontsize=10))

    plt.subplots_adjust(top=0.900, bottom=0.550, left=0.055,  right=0.970,  hspace=0.200, wspace=0.125)
    plt.savefig("acc_alg_bars.pdf")
    plt.show()


def plot_all_letters(data):
    make_panels(data, figsize=(8.9, 2.5), label_fn=label_with_letters,
                legend_kw=dict(loc="lower center", anchor=(0.5, -0.04), ncol=2, fontsize=10))

    plt.subplots_adjust(top=0.920, bottom=0.560, left=0.020,  right=0.955,  hspace=0.200, wspace=0.060)
    plt.savefig("acc_alg_bars_letters.pdf")
    plt.show()


def main():
    df = pd.read_csv(INPUT_CSV)
    data = summarize(df)
    styling()
    plot_all(data)
    plot_all_letters(data)   # alternative layout


if __name__ == "__main__":
    main()