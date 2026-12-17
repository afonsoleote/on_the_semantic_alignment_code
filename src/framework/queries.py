import itertools

from matplotlib import layout_engine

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


def consistent_labelings(setup):
    labelings = []
    i =0
    for values in itertools.product([False, True], repeat=len(setup.attributes)):
        V = dict(zip(setup.attributes, values))
        if all(f.eval(V) for f in setup.K):
            labelings.append(V)
        i += 1
    print(len(labelings), i, 2**len(setup.attributes))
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
        #if a == concept or a in phi.atoms():
        if a == concept or a in phi.atoms() or a in {'three_wagons'}:
            continue
        if not relevant(a, phi, labelings, setup.K, S):
            result.append(a)
    return result

def dependence_atoms(phi):
    # kind: 'Atom', 'And', 'Or', ...
    kind = type(phi).__name__

    # a single attribute always decides the concept so no condition
    if kind == 'Atom':
        return [(phi.name, {})]

    atoms = []
    for part in phi.fs:
        # the attribute of this part
        if type(part).__name__ == 'Not':
            attribute = part.f.name
        else:
            attribute = part.name

        # the other parts are fixed so that this attribute alone decides the concept
        condition = {}
        for other in phi.fs:
            if other is part:
                continue

            # the attribute of the other part, and whether it appears negated
            if type(other).__name__ == 'Not':
                b, positive = other.f.name, False
            else:
                b, positive = other.name, True

            if kind == 'And':
                # conjunction: the other part must be true
                condition[b] = positive
            else:
                # disjunction: the other part must be false
                condition[b] = not positive

        atoms.append((attribute, condition))
    return atoms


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


def condition_string(condition):
    literals = []
    for b, value in condition.items():
        if value:
            literals.append(b)
        else:
            literals.append('¬' + b)
    return ', '.join(literals)


def query_string(concept, dependence, independence):
    g = 'g_' + concept
    atoms = []
    for a, condition in dependence:
        if condition:
            atoms.append(f'¬({g} ⊥⊥ {a} | {condition_string(condition)})')
        else:
            atoms.append(f'¬({g} ⊥⊥ {a})')
    for a in independence:
        atoms.append(f'({g} ⊥⊥ {a})')
    return ' ∧ '.join(atoms)

def atom_string(concept, relation, attribute, conditionals):
    text = f'g_{concept} ⊥⊥ {attribute}'
    if conditionals:
        parts = []
        for a in conditionals:
            if conditionals[a] == 1:
                parts.append(a)
            else:
                parts.append('¬' + a)
        text += ' | ' + ', '.join(parts)
    if relation == 'dependence':
        return f'¬({text})'
    return f'({text})'


def query_atoms(setup):
    labelings = consistent_labelings(setup)
    queries = {}
    for concept in setup.concepts:
        atoms = []
        for attribute, condition in dependence_atoms(setup.concepts[concept]):
            conditionals = {}
            for a in condition:
                conditionals[a] = int(condition[a])
            atoms.append({'relation': 'dependence', 'attribute': attribute, 'conditionals': conditionals})
        for attribute in independence_attributes(concept, setup, labelings):
            atoms.append({'relation': 'independence', 'attribute': attribute, 'conditionals': {}})
        for atom in atoms:
            atom['atom'] = atom_string(concept, atom['relation'], atom['attribute'], atom['conditionals'])
        queries[concept] = atoms
    return queries


if __name__ == '__main__':
    n_probes = 0
    for name, setup in SETUPS.items():
        labelings = consistent_labelings(setup)
        print(f'%%%%% {name} %%%%%')
        print(f'attributes ({len(setup.attributes)}): {", ".join(setup.attributes)}')
        print()
        for concept in setup.concepts:
            phi = setup.concepts[concept]
            dependence = dependence_atoms(phi)
            independence = independence_attributes(concept, setup, labelings)
            n_atoms = len(dependence) + len(independence)
            print(f'g_{concept}   ({concept} := {formula_string(phi)})')
            print(f'  query ({n_atoms}):  {query_string(concept, dependence, independence)}')
            print()
        print()
    print(f'{n_probes} probes')
