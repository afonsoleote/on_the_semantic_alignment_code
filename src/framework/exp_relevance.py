import itertools
from configs.experimental_setup import (AdultSetup, CelebASetup, CUBSetup, GTSRBSetup,
                                        XTRAINSSetup)
from src.framework.symbolic_cf import SymbolicCF

SETUPS = {
    'XTRAINS': XTRAINSSetup,
    'GTSRB': GTSRBSetup,
    'CUB': CUBSetup,
    'CelebA': CelebASetup,
    'Adult': AdultSetup,
}

MODELS = {
    'XTRAINS': ['fA', 'fB', 'fC'],
    'GTSRB': ['fGTSRB'],
    'CUB': ['fCUB'],
    'CelebA': ['fCelebA'],
    'Adult': ['fAdult'],
}


def consistent_labelings(setup):
    labelings = []
    for values in itertools.product([False, True], repeat=len(setup.attributes)):
        V = dict(zip(setup.attributes, values))
        if all(f.eval(V) for f in setup.K):
            labelings.append(V)
    return labelings


def relevant(a, phi, labelings, K, S):
    for V in labelings:
        for counterfactual in S.consistency_changes(V, a, K):
            if phi.eval(counterfactual) != phi.eval(V):
                return True
    return False


def independence_attributes(concept, setup, labelings, S=SymbolicCF()):
    phi = setup.concepts[concept]
    result = []
    for a in setup.attributes:
        if a == concept or a in phi.atoms():
            continue
        if not relevant(a, phi, labelings, setup.K, S):
            result.append(a)
    return result


def formula_string(formula):
    kind = type(formula).__name__
    if kind == 'Atom':
        return formula.name
    if kind == 'Not':
        return '¬' + formula_string(formula.f)
    if kind == 'And':
        return '(' + ' ∧ '.join(formula_string(f) for f in formula.fs) + ')'
    if kind == 'Or':
        return '(' + ' ∨ '.join(formula_string(f) for f in formula.fs) + ')'
    if kind == 'Implies':
        return '(' + formula_string(formula.f) + ' → ' + formula_string(formula.g) + ')'
    if kind == 'Iff':
        return '(' + formula_string(formula.f) + ' ↔ ' + formula_string(formula.g) + ')'
    raise ValueError(kind)


def query_string(concept, independence):
    g = 'g_' + concept
    atoms = [f'¬({g} ⊥⊥ a_{concept})'] + [f'({g} ⊥⊥ {a})' for a in independence]
    return ' ∧ '.join(atoms)


if __name__ == '__main__':
    n_probes = 0
    for name, setup in SETUPS.items():
        labelings = consistent_labelings(setup)
        print(f'===== {name} =====')
        print(f'attributes ({len(setup.attributes)}): {", ".join(setup.attributes)}')
        print()
        for concept in setup.concepts:
            independence = independence_attributes(concept, setup, labelings)
            n_atoms = 1 + len(independence)
            print(f'g_{concept}   (a_{concept} ↔ {formula_string(setup.concepts[concept])})')
            print(f'  query ({n_atoms}):  {query_string(concept, independence)}')
            print()
            n_probes += len(MODELS[name])
        print()
