import os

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


def get_config(config, dataset_cfg, model_cfg, concept, relation, attribute, conditionals, seed, probe,
               corr_pair, corr, context):
    config['seed'] = seed
    config['dataset_cfg'] = dataset_cfg
    config['model_cfg'] = model_cfg
    config['out_concept'] = concept
    config['probe'] = probe

    config['corr_pair'] = corr_pair
    config['corr'] = corr
    config['context'] = context

    config['relation'] = relation
    config['attribute'] = attribute
    config['conditionals'] = conditionals

    text = f'g_{concept} ⊥⊥ {attribute}'
    if conditionals:
        text += ' | ' + ', '.join(a if v == 1 else '¬' + a for a, v in conditionals.items())
    if relation == 'dependence':
        config['atom'] = f'¬({text})'
    else:
        config['atom'] = f'({text})'

    return ExperimentConfig(config)


def get_all_configs(runs=None, probes=None, corr_levels=None, pairs=None, dataset_cfgs=None, model_cfgs=None):
    configs = []

    if dataset_cfgs is None:
        dataset_cfgs = [XTRAINSConfig]

    if model_cfgs is None:
        model_cfgs = [TypeAConfig]

    if corr_levels is None:
        corr_levels = [0, 0.2, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98, 1.0]

    if pairs is None:
        pairs = [
            ('PassengerCar', ('circle_cargo', 'reinforced_car'), 'freight_cargo'),
        ]

    if runs is None:
        runs = [0, 1, 2, 3, 4]

    if probes is None:
        probes = ["linear"]

    print("[INFO] Generating all configs")
    for run_seed in runs:
        for dataset_cfg in dataset_cfgs:
            for model_cfg in model_cfgs:
                for probe in probes:
                    for concept, corr_pair, context in pairs:
                        for corr in corr_levels:
                            for relation, attribute in [('dependence', corr_pair[0]), ('independence', corr_pair[1])]:
                                for conditionals in [{}, {context: 1}, {context: 0}]:
                                    cfg = get_config(get_common_config(),
                                                     dataset_cfg,
                                                     model_cfg,
                                                     concept,
                                                     relation,
                                                     attribute,
                                                     conditionals,
                                                     run_seed,
                                                     probe,
                                                     corr_pair,
                                                     corr,
                                                     context)

                                    probe_path_id = (f"{run_seed}/{model_cfg.id}/{probe}/{concept}/"
                                                     f"{corr_pair[0]}-{corr_pair[1]}/{context}/{corr}")

                                    condition_id = ','.join(f'{a}={v}' for a, v in conditionals.items())
                                    out_dir = f"{probe_path_id}/{relation}/{attribute}"
                                    if condition_id:
                                        out_dir += f"__{condition_id}"

                                    cfg["out_dir"] = out_dir
                                    cfg["probe_path_id"] = probe_path_id

                                    configs.append(cfg)

    print(f"[INFO] Generated {len(configs)} configs.")
    return configs


if __name__ == "__main__":
    cfgs = get_all_configs()
    for c in cfgs:
        print(c['out_dir'], ' ', c['atom'])