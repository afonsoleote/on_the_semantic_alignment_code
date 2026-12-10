from dataclasses import dataclass

from src.utils.propositional_logic import Atom, Iff, Or, Implies, And, Not


@dataclass
class Setup:
    attributes: list
    K: list
    concepts: dict

XTRAINSSetup = Setup(
    attributes=['circle_cargo', 'freight_cargo', 'empty_cargo', 'non_empty_cargo',
                'reinforced_car', 'open_roof', 'long_wagon', 'short_wagon', 'circle_long_wagon',
                'two_circle_cargos', 'two_long_wagons', 'two_freight_cargos',
                'three_wagons'],
    
    K=[
        # every wagon has one cargo type and one length
        Or(Atom('circle_cargo'), Atom('freight_cargo'), Atom('empty_cargo')),
        Or(Atom('long_wagon'), Atom('short_wagon')),
        Iff(Atom('non_empty_cargo'), Or(Atom('circle_cargo'), Atom('freight_cargo'))),

        # "two X" and "X on a long wagon" imply "some X"
        Implies(Atom('two_long_wagons'), Atom('long_wagon')),
        Implies(Atom('two_circle_cargos'), Atom('circle_cargo')),
        Implies(Atom('two_freight_cargos'), Atom('freight_cargo')),
        Implies(Atom('circle_long_wagon'), And(Atom('circle_cargo'), Atom('long_wagon'))),

        # a wagon has one cargo, so more cargos need more wagons
        Implies(And(Atom('freight_cargo'), Atom('two_circle_cargos')), Atom('three_wagons')),
        Implies(And(Atom('circle_cargo'), Atom('two_freight_cargos')), Atom('three_wagons')),
        Implies(And(Atom('empty_cargo'), Atom('two_circle_cargos')), Atom('three_wagons')),
        Implies(And(Atom('empty_cargo'), Atom('two_freight_cargos')), Atom('three_wagons')),
        Implies(And(Atom('circle_cargo'), Atom('freight_cargo'), Atom('empty_cargo')), Atom('three_wagons')),
        Implies(Atom('three_wagons'), Or(Atom('empty_cargo'), Atom('two_circle_cargos'), Atom('two_freight_cargos'))),

        # at most 4
        Not(And(Atom('empty_cargo'), Atom('two_circle_cargos'), Atom('two_freight_cargos'))),

        # no short wagon means all wagons are long
        Implies(And(Atom('circle_cargo'), Not(Atom('short_wagon'))), Atom('circle_long_wagon')),
        Implies(And(Atom('two_circle_cargos'), Not(Atom('short_wagon'))), Atom('two_long_wagons')),
        Implies(And(Atom('two_freight_cargos'), Not(Atom('short_wagon'))), Atom('two_long_wagons')),
        Implies(And(Atom('three_wagons'), Not(Atom('short_wagon'))), Atom('two_long_wagons')),

        # short wagon and two long wagons imply three wagons
        Implies(And(Atom('short_wagon'), Atom('two_long_wagons')), Atom('three_wagons')),
    ],

    concepts={
        'FreightWagon': Atom('freight_cargo'),
        'WarTrain': And(Atom('circle_cargo'), Atom('reinforced_car')),
        'EmptyTrain': And(Atom('empty_cargo'), Not(Atom('non_empty_cargo'))),
        'PassengerCar': Atom('circle_cargo'),
        'ReinforcedCar': Atom('reinforced_car'),
        'PassengerTrain': Or(Atom('circle_long_wagon'), Atom('two_circle_cargos')),
        'LongTrain': Or(Atom('two_long_wagons'), Atom('three_wagons')),
        'FreightTrain': Atom('two_freight_cargos'),
        'LongWagon': Atom('long_wagon'),
        'RuralTrain': And(Atom('empty_cargo'), Atom('non_empty_cargo'), Atom('short_wagon')),
        'MixedTrain': And(Atom('empty_cargo'), Atom('freight_cargo'), Atom('circle_cargo')),
        'OpenRoofCar': Atom('open_roof'),
    },
)

GTSRBSetup = Setup(
    attributes=['Symbol', 'Black_Bar', 'Black_Symbol', 'Red_Ground',
                'Symbol_Speed80', 'Post', 'White_Ground'],
    K=[
        # an 80 sign is a black symbol
        Implies(Atom('Symbol_Speed80'), Atom('Black_Symbol')),

        # and is the only symbol on a sign that contains it
        Implies(Atom('Symbol_Speed80'), Atom('Symbol')),

        # a black symbol is a symbol
        Implies(Atom('Black_Symbol'), Atom('Symbol')),

        # one background color per sign
        Not(And(Atom('Red_Ground'), Atom('White_Ground'))),
    ],

    concepts={
        'Symbol': Atom('Symbol'),
        'Black_Symbol': Atom('Black_Symbol'),
        'Symbol_Speed80': Atom('Symbol_Speed80'),
        'Red_Ground': Atom('Red_Ground'),
        'White_Ground': Atom('White_Ground'),
        'Black_Bar': Atom('Black_Bar'),
        'Post': Atom('Post'),
    },
)


CUBSetup = Setup(
    attributes=['attr_4', 'attr_5', 'attr_104', 'attr_112', 'attr_134', 'attr_148',
                'attr_198', 'attr_204', 'attr_306', 'attr_307'],
    K=[
        # a bird has one bill shape
        Not(And(Atom('attr_4'), Atom('attr_5'))),
    ],

    concepts={
        'attr_4': Atom('attr_4'),
        'attr_5': Atom('attr_5'),
        'attr_104': Atom('attr_104'),
        'attr_112': Atom('attr_112'),
        'attr_134': Atom('attr_134'),
        'attr_148': Atom('attr_148'),
        'attr_198': Atom('attr_198'),
        'attr_204': Atom('attr_204'),
        'attr_306': Atom('attr_306'),
        'attr_307': Atom('attr_307'),
    },
)

CelebASetup = Setup(
    attributes=['Bald', 'Bangs', 'Black_Hair', 'Blond_Hair', 'Brown_Hair', 'Bushy_Eyebrows',
                'Eyeglasses', 'Male', 'Mouth_Slightly_Open', 'Mustache', 'No_Beard',
                'Pale_Skin', 'Young'],
    K=[
        # one hair color at most
        Not(And(Atom('Black_Hair'), Atom('Blond_Hair'))),
        Not(And(Atom('Black_Hair'), Atom('Brown_Hair'))),
        Not(And(Atom('Blond_Hair'), Atom('Brown_Hair'))),

        # a bald person has no bangs and no hair color
        Implies(Atom('Bald'), Not(Atom('Bangs'))),
        Implies(Atom('Bald'), Not(Or(Atom('Black_Hair'), Atom('Blond_Hair'), Atom('Brown_Hair')))),

        # a mustache is a kind of beard
        Not(And(Atom('Mustache'), Atom('No_Beard'))),

        # facial hair means male
        Implies(Atom('Mustache'), Atom('Male')),
        Implies(Not(Atom('No_Beard')), Atom('Male')),
    ],
    concepts={
        'Bald': Atom('Bald'),
        'Bangs': Atom('Bangs'),
        'Blond_Hair': Atom('Blond_Hair'),
        'Brown_Hair': Atom('Brown_Hair'),
        'Black_Hair': Atom('Black_Hair'),
        'Mustache': Atom('Mustache'),
        'Eyeglasses': Atom('Eyeglasses'),
        'Male': Atom('Male'),
        'Bushy_Eyebrows': Atom('Bushy_Eyebrows'),
    },
)


AdultSetup = Setup(
    attributes=['white', 'us_native', 'educ_ge13', 'prof_or_exec', 'married_civ', 'husband',
                'male', 'age_odd', 'age_30_55', 'hours_ge45', 'has_gain', 'has_loss'],
    K=[],
    concepts={
        'c_advanced_credential': And(Atom('educ_ge13'), Atom('prof_or_exec')),
        'c_married_man': And(Atom('married_civ'), Atom('husband'), Atom('male')),
        'c_demographic_majority': And(Atom('white'), Atom('us_native')),
        'c_investment_activity': Or(Atom('has_gain'), Atom('has_loss')),
        'c_prime_working': And(Atom('age_30_55'), Atom('hours_ge45')),
        'c_odd_age': Atom('age_odd'),
    },
)
