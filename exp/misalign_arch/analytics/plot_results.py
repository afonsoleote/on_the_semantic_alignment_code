import pandas as pd
import matplotlib.pyplot as plt

INPUT_CSV = "results_processed.csv"


def main():
    df = pd.read_csv(INPUT_CSV)

    table = df[["corr", "probe", "atom", "semantics", "semantics_std", "alg", "alg_std", "test_acc", "test_acc_std", "tr_loss"]]

    table = table.round(3).astype(object)
    table["tr_loss"] = df["tr_loss"].map(lambda x: f"{x:.3e}")

    fig, ax = plt.subplots(figsize=(12,4))
    ax.axis("off")
    t = ax.table(cellText=table.values, colLabels=table.columns, loc="center")
    t.set_fontsize(10)
    t.auto_set_column_width(range(len(table.columns)))

    plt.show()


if __name__ == "__main__":
    main()