import itertools
import random

from configs.dataset import XTRAINSConfig
from configs.experimental_setup import XTRAINSSetup
from src.framework.realization_cf import Realization
from src.generation.xtrains.config_generator import gen_cargo_settings
from src.generation.xtrains.utils import render_in_mem
from src.utils.common_paths import DATASETS_PATH
from src.utils.pickle import read_configs

VALUES = {
    'cargo_type': ['none', 'ssquare', 'msquare', 'circle', 'triangle', 'invtriangle', 'diamond', 'hexagon'],
    'shape': ['box', 'trapezoid', 'superellipse', 'reinforced'],
    'roof': ['open', 'flat', 'triangular', 'saw'],
    'width': [1.0, 1.42],
}

# wagon-level attributes definitions
def circle(car):
    return car['cargo_type'] == 'circle'


def freight(car):
    return car['cargo_type'] in ['ssquare', 'msquare', 'xlsquare', 'triangle', 'invtriangle', 'diamond', 'hexagon']


def empty(car):
    return car['cargo_type'] == 'none'


def reinforced(car):
    return car['shape'] == 'reinforced'


def open_roof(car):
    return car['roof'] == 'open' and car['shape'] not in ('ellipse', 'hexagon')


def long(car):
    return car['width'] == 1.42


def short(car):
    return car['width'] != 1.42


def circle_long(car):
    return circle(car) and long(car)


def non_empty(car):
    return car['cargo_type'] != 'none'

VALUATIONS = {
    'circle_cargo': (circle, 1),
    'freight_cargo': (freight, 1),
    'empty_cargo': (empty, 1),
    'non_empty_cargo': (non_empty, 1),
    'reinforced_car': (reinforced, 1),
    'open_roof': (open_roof, 1),
    'long_wagon': (long, 1),
    'short_wagon': (short, 1),
    'circle_long_wagon': (circle_long, 1),
    'two_circle_cargos': (circle, 2),
    'two_long_wagons': (long, 2),
    'two_freight_cargos': (freight, 2),
    'three_wagons': (lambda car: True, 3),
}

def valuation(cfg):
    cars = [car for _, car in cfg['cars']]
    V = {a: sum(pred(car) for car in cars) >= n for a, (pred, n) in VALUATIONS.items()}
    V['three_wagons'] = len(cars) >= 3
    return V


def apply(cfg, edits):
    """Copy of the config with the edits applied. an edit is (wagon, property, value), and the special property 'remove' removes the wagon.
    """
    # copy the config and each wagon, so the original config is never modified
    new = dict(cfg)
    cars = []
    for name, car in cfg['cars']:
        cars.append(dict(car))

    removed = []
    for wagon, prop, value in edits:
        # removals are applied at the end, so wagon indices stay valid
        if prop == 'remove':
            removed.append(wagon)
            continue
        # an empty wagon that gets cargo needs a size and position for it
        if prop == 'cargo_type' and cars[wagon]['cargo_type'] == 'none':
            num, rad, edge, y = gen_cargo_settings(new, value, cars[wagon]['width'])
            cars[wagon]['cargo_num'] = num
            cars[wagon]['cargo_rad'] = rad
            cars[wagon]['cargo_edge'] = edge
            cars[wagon]['cargo_y'] = y
        cars[wagon][prop] = value

    # rebuild the wagon list without the removed wagons, renamed c0, c1, ...
    new['cars'] = []
    for wagon in range(len(cars)):
        if wagon not in removed:
            name = 'c' + str(len(new['cars']))
            new['cars'].append((name, cars[wagon]))
    return new



def possible_edits(cfg, changes):
    """ singular edits that make one wagon start or stop satisfying the predicate
    of an attribute that S changed """
    edits = []
    for attribute, value in changes:
        for wagon in range(len(cfg['cars'])):
            car = cfg['cars'][wagon][1]

            # three_wagons can only become false, by removing a wagon
            if attribute == 'three_wagons':
                edit = (wagon, 'remove', None)
                if edit not in edits:
                    edits.append(edit)
                continue

            # the wagon predicate that changes the attribute's valuation
            pred = VALUATIONS[attribute][0]

            if pred(car) == value:
                continue

            # change properties of the wagon's config
            # and keep those that make the wagon agree with what S asked for
            for prop in VALUES:
                for v in VALUES[prop]:
                    if v == car[prop]:
                        continue
                    edited_car = dict(car)
                    edited_car[prop] = v
                    edit = (wagon, prop, v)
                    if pred(edited_car) == value and edit not in edits:
                        edits.append(edit)
    return edits

def same_property_twice(edit_set):
    """True if two edits change the same property of the same wagon."""
    # already tried at a smaller k, so it can be skipped
    seen = []
    for wagon, prop, value in edit_set:
        if (wagon, prop) in seen:
            return True
        seen.append((wagon, prop))
    return False


class XTRAINSRealization(Realization):
    def __init__(self,
                 df=None,
                 configs=None,
                 setup=XTRAINSSetup, name_col=XTRAINSConfig.img_path_col,
                 max_edits=4, render=render_in_mem):

        self.df = pd.read_csv(XTRAINSConfig.labels_path) if df is None else df
        if configs is None:
            configs = read_configs(XTRAINSConfig.configs_path, datasets_path=str(DATASETS_PATH), as_dict=True)
        self.configs = configs
        self.name_col = name_col
        self.max_edits = max_edits
        self.render = render
        self.attributes = setup.attributes

    def config(self, x):
        return self.configs[self.df.loc[x, self.name_col]]


    def edited_config(self, x, V, Vcf):
        """The fewest edits that make every change S asked for, ties broken by render_seed."""
        cfg = self.config(x)
        changes = self.changes(V, Vcf)

        # PER WAGON: single edits that move one wagon toward what S asked for
        edits = possible_edits(cfg, changes)

        # PER TRAIN: combine k wagon edits
        for k in range(1, self.max_edits + 1):
            solutions = []
            for edit_set in itertools.combinations(edits, k):
                # two values for the same wagon property, skip (e.g. two cargo edits)
                if same_property_twice(edit_set):
                    continue
                new = apply(cfg, edit_set)
                realized = valuation(new)

                # check if the amount of modifications is enough for the predicate to flip
                done = True
                for a, value in changes: # for a in Vcf:
                    if realized[a] != value: # if realized[a] != Vcf[a]:
                        done = False

                if done:
                    solutions.append(new)
            if solutions:
                return random.Random(cfg['render_seed']).choice(solutions)
        return None

    def realize(self, x, V, Vcf):
        new = self.edited_config(x, V, Vcf)
        if new is None:
            return None
        return self.render(new)

def realization_rate(df, setup, R, attr, n=1000):
    """How many of the first n samples with attr = 1 can be realized."""
    from src.framework.symbolic_cf import SymbolicCF
    from src.framework.counterfactual_intervention import labeling
    S = SymbolicCF()
    xs = list(df.index[df[attr] == 1][:n])
    realized = 0
    for x in xs:
        V = labeling(df, x, setup.attributes)
        Vcf = S(V, attr, setup.K, seed=x)
        if R.edited_config(x, V, Vcf) is not None:
            realized += 1
    return realized, len(xs)

if __name__ == '__main__':
    import copy

    import matplotlib.pyplot as plt
    import pandas as pd
    from src.framework.counterfactual_intervention import counterfactual_intervention, labeling

    df = pd.read_csv(XTRAINSConfig.labels_path)
    exp_setup = XTRAINSSetup

    attr = 'two_circle_cargos'

    K = exp_setup.K
    R = XTRAINSRealization(df)

    for attr in exp_setup.attributes:
        realized, total = realization_rate(df, exp_setup, R, attr)
        print(f'{attr:20s} {realized:5d} / {total:5d}')

    for x in [x for x in df[df[attr] == 1].index]:
        V = labeling(df, x, exp_setup.attributes)
        x_cf = counterfactual_intervention(x, V, attr, K, R, seed=x)
        if x_cf is None:
            continue
        fig, ax = plt.subplots(1, 2, figsize=(8, 4))
        ax[0].imshow(render_in_mem(copy.deepcopy(R.config(x))))
        ax[0].set_title('before')
        ax[1].imshow(x_cf)
        ax[1].set_title('after')
        for axis in ax:
            axis.axis('off')
        fig.suptitle(f'{attr}, {df.loc[x, R.name_col]}')
        plt.show()
