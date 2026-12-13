import os
import pickle

from configs import ExperimentConfig
from configs.dataset import XTRAINSConfig
from configs.main_model import TypeAConfig


def name():
    return os.path.split(os.path.dirname(__file__))[-1]


def get_common_config():
    config = dict()

    config['id'] = name()

    config['device'] = 'cpu'
    config['batch_size'] = 32

    config['tr_size'] = 800
    config['val_size'] = 200
    config['test_size'] = 1000

    return config


def get_config(config, dataset_cfg, model_cfg, concept, relation, attribute, seed, probe, corr_pair, corr,
               to_extract, ranking, rank):
    config['seed'] = seed
    config['dataset_cfg'] = dataset_cfg
    config['model_cfg'] = model_cfg
    config['out_concept'] = concept
    config['probe'] = probe

    config['to_extract'] = to_extract
    config['ranking'] = ranking
    config['rank'] = rank

    config['corr_pair'] = corr_pair
    config['corr'] = corr

    config['relation'] = relation
    config['attribute'] = attribute
    if relation == 'dependence':
        config['atom'] = f'¬(g_{concept} ⊥⊥ {attribute})'
    else:
        config['atom'] = f'(g_{concept} ⊥⊥ {attribute})'
    config['conditionals'] = None

    return ExperimentConfig(config)


def get_all_configs(runs=None, probes=None, corr_levels=None, pairs=None, dataset_cfgs=None, model_cfgs=None):
    configs = []

    if dataset_cfgs is None:
        dataset_cfgs = [XTRAINSConfig]

    if model_cfgs is None:
        model_cfgs = [TypeAConfig]

    if corr_levels is None:
        corr_levels = [0.95]

    if pairs is None:
        pairs = [
            ('PassengerCar', ('circle_cargo', 'reinforced_car')),
        ]

    if runs is None:
        runs = [0, 1, 2, 3, 4]

    if probes is None:
        probes = ["linear", "nn_standard"]

    with open("procedure_unit_rankings.pickle", "rb") as f:
        rankings = pickle.load(f)

    print("[INFO] Generating all configs")
    for run_seed in runs:
        for dataset_cfg in dataset_cfgs:
            for model_cfg in model_cfgs:
                for probe in probes:
                    for ranking in rankings:
                        for i, to_extract in enumerate(rankings[ranking]):
                            rank = i + 1
                            for concept, corr_pair in pairs:
                                for corr in corr_levels:
                                    for relation, attribute in [('dependence', corr_pair[0]), ('independence', corr_pair[1])]:
                                        cfg = get_config(get_common_config(),
                                                         dataset_cfg,
                                                         model_cfg,
                                                         concept,
                                                         relation,
                                                         attribute,
                                                         run_seed,
                                                         probe,
                                                         corr_pair,
                                                         corr,
                                                         to_extract,
                                                         ranking,
                                                         rank)

                                        probe_path_id = (f"{run_seed}/{model_cfg.id}/{probe}/{ranking}/{rank}/"
                                                         f"{concept}/{corr_pair[0]}-{corr_pair[1]}/{corr}")

                                        cfg["out_dir"] = f"{probe_path_id}/{relation}/{attribute}"
                                        cfg["probe_path_id"] = probe_path_id

                                        configs.append(cfg)

    print(f"[INFO] Generated {len(configs)} configs.")
    return configs


if __name__ == "__main__":
    cfgs = get_all_configs()
    for c in cfgs:
        print(c['out_dir'], ' ', c['atom'])