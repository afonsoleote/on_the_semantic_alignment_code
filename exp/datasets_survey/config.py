import os

from configs import ExperimentConfig
from configs.dataset import XTRAINSConfig, GTSRBConfig, CUBConfig, CelebaConfig, AdultConfig
from src.framework.queries import query_atoms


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


def get_config(config, dataset_cfg, model_cfg, concept, atom, seed, probe):
    config['seed'] = seed
    config['dataset_cfg'] = dataset_cfg
    config['model_cfg'] = model_cfg
    config['out_concept'] = concept
    config['probe'] = probe

    # the atomic query evaluated by this experiment
    config['atom'] = atom['atom']
    config['relation'] = atom['relation']
    config['attribute'] = atom['attribute']
    config['conditionals'] = atom['conditionals']

    return ExperimentConfig(config)


def get_all_configs(runs=None, dataset_cfgs=None, probes=None):
    configs = []

    if dataset_cfgs is None:
        dataset_cfgs = [XTRAINSConfig,  GTSRBConfig, CUBConfig, CelebaConfig, AdultConfig,] # GTSRBConfig, CUBConfig, CelebaConfig, ]
    if runs is None:
        runs = [0] # , 1, 2, 3, 4]
    if probes is None:
        probes = ["linear"]  # , "lgbm", "ridge", "nn_standard"]

    print("[INFO] Computing the atomic queries")
    queries = {}
    for dataset_cfg in dataset_cfgs:
        queries[dataset_cfg.id] = query_atoms(dataset_cfg.exp_setup)

    print("[INFO] Generating all configs")
    for run_seed in runs:
        for dataset_cfg in dataset_cfgs:
            for main_cfg in dataset_cfg.models:
                for probe in probes:
                    for concept in main_cfg.concepts:
                        for atom in queries[dataset_cfg.id][concept]:
                            cfg = get_config(get_common_config(),
                                             dataset_cfg,
                                             main_cfg,
                                             concept,
                                             atom,
                                             run_seed,
                                             probe)

                            probe_path_id = f"{run_seed}/{main_cfg.id}/{probe}/{concept}"

                            condition_id = ','.join(f'{a}={v}' for a, v in atom['conditionals'].items())
                            out_dir = f"{probe_path_id}/{atom['relation']}/{atom['attribute']}"
                            if condition_id:
                                out_dir += f"__{condition_id}"

                            cfg["out_dir"] = out_dir
                            cfg["probe_path_id"] = probe_path_id

                            configs.append(cfg)

    print(f"[INFO] Generated {len(configs)} configs.")
    return configs


if __name__ == "__main__":
    cfgs = get_all_configs()
    print(f"[INFO] Generated {len(cfgs)} configs.")