import random


class SymbolicCF:

    def flip(self, labeling, attributes):
        new_labeling = dict(labeling)
        for attribute in attributes:
            new_labeling[attribute] = not new_labeling[attribute]
        return new_labeling

    def distance_set_inclusion(self, labeling, other):
        differ = set()
        for attribute in labeling:
            if labeling[attribute] != other[attribute]:
                differ.add(attribute)
        return frozenset(differ)

    def consistency_changes(self, labeling, target, K):
        """The valid, plausible and minimal counterfactuals: flip the target, then flip
        only what K forces, minimally wrt set inclusion."""

        found = []
        level = {frozenset([target])}
        while level:
            next_level = set()
            for changed in level:

                # minimality
                contains_found = False
                for counterfactual in found:
                    if self.distance_set_inclusion(labeling, counterfactual).issubset(changed):
                        contains_found = True
                if contains_found:
                    continue

                counterfactual = self.flip(labeling, changed)
                false_formulas = []
                for formula in K:
                    if not formula.eval(counterfactual):
                        false_formulas.append(formula)

                # option 1: consistent with K -> a minimal and plausible counterfactual
                if not false_formulas:
                    found.append(counterfactual)
                    continue

                # option 2: not consistent with K -> more changes are needed
                for attribute in false_formulas[0].atoms():
                    if attribute not in changed:
                        next_level.add(changed.union([attribute]))
            level = next_level

            # fixed order before returning them (sorted by how many they change and then lexicographically)
            found.sort(key=lambda cf: (len(self.distance_set_inclusion(labeling, cf)),
                                                   sorted(self.distance_set_inclusion(labeling, cf))))

        return found

    def select(self, candidates, seed):
        """Pseudo-random choice among the candidates."""
        return random.Random(seed).choice(candidates)

    def __call__(self, labeling, target, K, seed=0):
        return self.select(self.consistency_changes(labeling, target, K), seed)