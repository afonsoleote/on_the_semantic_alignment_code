import pandas as pd

from src.framework.tnorms import tnorm_min

INPUT_CSV = "results.csv"
OUTPUT_CSV = "results_processed.csv"

PROBE_KEY = ["dataset_cfg", "model_cfg", "out_concept"]

MODEL_ORDER = ["type_a", "type_b", "type_c", "class_id", "species", "attractive", "income"]

CONCEPT_ORDER = [
    # XTRAINS
    "FreightWagon", "WarTrain", "EmptyTrain", "ReinforcedCar", "PassengerTrain", "LongTrain",
    "FreightTrain", "LongWagon", "RuralTrain", "MixedTrain", "OpenRoofCar",

    # GTSRB
    "Symbol", "Black_Symbol", "Symbol_Speed80", "Red_Ground", "White_Ground", "Black_Bar", "Post",

    # CUB
    "attr_4", "attr_5", "attr_104", "attr_112", "attr_134", "attr_148", "attr_198", "attr_204",
    "attr_226", "attr_306", "attr_307",

    # CelebA
    "Bald", "Bangs", "Blond_Hair", "Brown_Hair", "Black_Hair", "Mustache", "Eyeglasses", "Male",
    "Bushy_Eyebrows",

    # Adult
    "c_advanced_credential", "c_married_man", "c_demographic_majority", "c_investment_activity",
    "c_prime_working", "c_odd_age",
]

df = pd.read_csv(INPUT_CSV)

model_position = {m: i for i, m in enumerate(MODEL_ORDER)}
concept_position = {c: i for i, c in enumerate(CONCEPT_ORDER)}
df = df.assign(_model=df["model_cfg"].map(model_position).fillna(len(MODEL_ORDER)),
               _concept=df["out_concept"].map(concept_position).fillna(len(CONCEPT_ORDER)))
df = df.sort_values(["_model", "_concept"], kind="stable")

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