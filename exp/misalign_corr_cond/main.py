import time

from exp.misalign_corr_cond.config import get_all_configs
from src.data.datamodules_generic import XTRAINSDataModule
from src.framework.metrics import causal_effect, causal_effect_abs
from src.utils.meta_run import load_or_train_probe, save_experiment, runner, save_summary

DATAMODULE_BY_ID = {
    'xtrains': XTRAINSDataModule,
}

def set_data(exp_config, context_prop):
    dataset_cfg = exp_config['dataset_cfg']
    dm_class = DATAMODULE_BY_ID[dataset_cfg.id]
    dm = dm_class(
        dataset_cfg,
        [exp_config['out_concept']],
        exp_config['batch_size'],
        exp_config['seed'],
        exp_config['device'],
        exp_config['model_cfg'],
    )

    target, other = exp_config['corr_pair']
    dm.set_context_correlated_splits(target, other, exp_config['context'], exp_config['corr'],
                                     context_prop,
                                     exp_config['tr_size'],
                                     exp_config['val_size'],
                                     exp_config['test_size'])
    return dm


def main(exp_config):
    ts = time.time()
    print(f"[INFO] Concept probe: {exp_config['out_concept']}, query: {exp_config['atom']}, "
          f"corr {exp_config['corr']} in context: {exp_config['context']}")

    dm = set_data(exp_config, 0.5)
    probe, train_results = load_or_train_probe(dm, exp_config)
    exp_config.update(train_results)

    names, x, x_cf = dm.get_activations_counterfactual_pairs(exp_config['attribute'], exp_config['conditionals'])

    preds = probe.predict(x)
    preds_cf = probe.predict(x_cf)
    preds_proba = probe.predict_proba(x)
    preds_proba_cf = probe.predict_proba(x_cf)

    exp_config['n_pairs'] = len(x)

    exp_config['c_effect'] = causal_effect(preds, preds_cf)
    exp_config['c_effect_abs'] = causal_effect_abs(preds, preds_cf)
    exp_config['c_effect_proba'] = causal_effect(preds_proba, preds_proba_cf)
    exp_config['c_effect_proba_abs'] = causal_effect_abs(preds_proba, preds_proba_cf)

    print(f"[INFO] c_effect: {exp_config['c_effect']:.2f}")
    print(f"[INFO] c_effect_abs: {exp_config['c_effect_abs']:.2f}")
    print(f"[INFO] c_effect_proba: {exp_config['c_effect_proba']:.2f}")
    print(f"[INFO] c_effect_proba_abs: {exp_config['c_effect_proba_abs']:.2f}")

    if exp_config['relation'] == 'dependence':
        exp_config['semantics'] = abs(exp_config['c_effect_proba_abs'])
    else:
        exp_config['semantics'] = 1 - abs(exp_config['c_effect_proba_abs'])

    print(f"[INFO] Semantics value of the atom: {exp_config['semantics']:.2f}")

    exp_config["time"] = round(time.time() - ts, 3)

    save_path = save_experiment(exp_config)
    print(f"[INFO] Saved to {save_path}")
    print(f"[INFO] Experiment {exp_config['id']} time: {exp_config['time']} s")


if __name__ == '__main__':
    exp_cfgs = get_all_configs()
    runner(exp_cfgs, main)
    save_summary(exp_cfgs[0]["id"])