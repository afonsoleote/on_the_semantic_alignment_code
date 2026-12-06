from .symbolic_cf import SymbolicCF

def counterfactual_intervention(x, V, a, K, R, S=SymbolicCF(), seed=0):
    """I = <S, R>
        x:    identifier of the input in the dataframe (so that it keeps general
              for all datasets with differnet input types (e.g. images, tabular,...)
        V:    labeling of x, a dict {attribute: bool}
        a:    target attribute to intervene on
        K:    background knowledge, a list of formulas
        R:    realization of the dataset
        S:    symbolic counterfactual function
    Returns: x¬a, the counterfactual input, or None if R cannot realize V¬a for x.
    """

    V_cf = S(V, a, K, seed)
    x_cf = R(x, V, V_cf)
    return x_cf
def labeling(df, x, attributes):
    """V(x): the attribute values of x in D."""
    return {a: bool(df.loc[x, a]) for a in attributes}