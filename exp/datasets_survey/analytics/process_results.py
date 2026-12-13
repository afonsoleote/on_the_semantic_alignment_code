import pandas as pd

from src.framework.tnorms import tnorm_min, tnorm_product

INPUT_CSV = "results.csv"
OUTPUT_CSV = "results_processed.csv"

PROBE_KEY = ["dataset_cfg", "model_cfg", "out_concept"]

df = pd.read_csv(INPUT_CSV)

RENAME = {'c_husband': 'c_married_man'}
df['out_concept'] = df['out_concept'].replace(RENAME)
for old, new in RENAME.items():
    df['atom'] = df['atom'].str.replace(f'g_{old} ', f'g_{new} ', regex=False)

rows = []
for (dataset, model, concept), probe_df in df.groupby(PROBE_KEY, sort=False):

    accuracy = probe_df.groupby("seed")["test_acc"].first()

    atoms = probe_df.groupby("atom", sort=False)["semantics"].agg(["mean", "std"])

    print(f"\n{model} | {concept}   accuracy {accuracy.mean():.3f} ± {accuracy.std():.3f}")
    for atom, values in atoms.iterrows():
        print(f"    {values['mean']:.3f} ± {values['std']:.3f}   {atom}")

    alignment = tnorm_min(atoms["mean"].tolist())
    min_atom = atoms["mean"].idxmin()
    alignment_std = atoms.loc[min_atom, "std"]
    print(f"  ∧ = {alignment:.3f} ± {alignment_std:.3f}  ({min_atom})")

    rows.append({
        "dataset_cfg": dataset,
        "model_cfg": model,
        "out_concept": concept,
        "accuracy": accuracy.mean(),
        "accuracy_std": accuracy.std(),
        "alignment": alignment,
        "alignment_std": alignment_std,
    })

pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False)