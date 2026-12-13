import copy

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import transforms

from configs.experimental_setup import GTSRBSetup, CUBSetup, AdultSetup, XTRAINSSetup, CelebASetup
from src.data.dataframe_data_handling import balanced_sample, filter_conditionals, sample_exact_correlation, \
    correlation, sample_context_correlation
from src.data.datasets import GenericDataset
from src.framework.counterfactual_intervention import labeling, counterfactual_intervention
from src.generation.adult.realization import AdultRealization
from src.generation.celeba.realization import CelebaRealization
from src.generation.cub.realization import CUBRealization
from src.generation.gtsrb.realization import GTSRBRealization
from src.generation.xtrains.realization import XTRAINSRealization
from src.generation.xtrains.utils import render_in_mem
from src.probing.activations_extractor import ActivationsExtractor
from src.utils.common_paths import DATASETS_PATH
from src.utils.nn_utils.checkpoint_utils import load_model
from src.utils.pickle import read_configs


class GenericDataModule:
    def __init__(self, dataset_config, out_features, batch_size, seed,
                 device, num_workers=0, target_transform=None):
        self.dataset_config = dataset_config
        self.out_features = out_features
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed
        self.device = device
        self.target_transform = target_transform
        self.df = pd.read_csv(dataset_config.labels_path)
        self.tr = None
        self.val = None
        self.test = None

######## handles splitting ########
    def _base_pools(self):
        """Set self.tr / self.val / self.test to index arrays.
        Depends on the specific dataset
        (some have predefined train/val/test/spltits,
        others dont, some have nans others dont..."""
        raise NotImplementedError


    def set_default_splits(self, tr_size, val_size, test_size, verbose=True):
        train_pool, test_pool = self._base_pools()

        self.test = balanced_sample(self, test_pool, test_size)

        pool = balanced_sample(self, train_pool, tr_size + val_size)
        labels = self.df.loc[pool, self.out_features[0]]
        self.tr, self.val = train_test_split(
            pool, test_size=val_size / (tr_size + val_size),
            stratify=labels, random_state=self.seed)

        if verbose:
            print(f'[INFO] train {len(self.tr)}  val {len(self.val)}  test {len(self.test)}')
            self._print_balance()

    def _print_balance(self):
        for name, idx in [('train', self.tr), ('val', self.val), ('test', self.test)]:
            if idx is None or len(idx) == 0:
                continue
            counts = self.df.loc[idx, self.out_features].mean().round(3).to_dict()
            print(f'[INFO] {name}: positive rate {counts}')

######## splitting with correlation ########
    def set_correlated_splits(self, target, other, corr, tr_size, val_size, test_size, verbose=True):
        rng = np.random.RandomState(self.seed)
        train_pool, test_pool = self._base_pools()

        pool = self.df.loc[train_pool]
        self.tr = sample_exact_correlation(pool, tr_size, target, other, corr, rng)
        self.val = sample_exact_correlation(pool.drop(self.tr), val_size, target, other, corr, rng)
        self.test = sample_exact_correlation(self.df.loc[test_pool], test_size, target, other, corr, rng)

        if verbose:
            print(f"Train correlation: {correlation(self.df, self.tr, target, other):.3f}")
            print(f"Validation correlation: {correlation(self.df, self.val, target, other):.3f}")
            print(f"Test correlation: {correlation(self.df, self.test, target, other):.3f}")

    def set_context_correlated_splits(self, target, other, context, corr, context_prop,
                                      tr_size, val_size, test_size, verbose=True):
        rng = np.random.RandomState(self.seed)
        train_pool, test_pool = self._base_pools()

        pool = self.df.loc[train_pool]
        self.tr = sample_context_correlation(pool, tr_size, target, other, context, corr, context_prop, rng)
        self.val = sample_context_correlation(pool.drop(self.tr), val_size, target, other, context, corr, context_prop, rng)
        self.test = sample_context_correlation(self.df.loc[test_pool], test_size, target, other, context, corr, context_prop, rng)

        if verbose:
            for name, idx in [('Train', self.tr), ('Validation', self.val), ('Test', self.test)]:
                inside = idx[self.df.loc[idx, context] == 1]
                outside = idx[self.df.loc[idx, context] == 0]
                print(f"{name} correlation with {context}: {correlation(self.df, inside, target, other):.3f}, "
                      f"without: {correlation(self.df, outside, target, other):.3f}")

######## data loading and preparation ########
    def _transform(self, stage):
        t = self.dataset_config.transform
        if isinstance(t, dict):
            return t['fit'] if stage in ('fit', 'train', 'trainval') else t['predict']
        return t


    def get_dataset(self, stage, index_split=None):
        temp_df = self.df if index_split is None else self.df.loc[index_split]
        return GenericDataset(temp_df.reset_index(drop=True),
                              self.dataset_config.load_input,
                              self._transform(stage),
                              self.out_features,
                              self.dataset_config,
                              self.target_transform)

    def _get_dataloader(self, dataset, shuffle):
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
        )

    def train_dataloader(self):
        return self._get_dataloader(self.get_dataset('fit', self.tr), shuffle=True)

    def val_dataloader(self):
        return self._get_dataloader(self.get_dataset('predict', self.val), shuffle=False)

    def test_dataloader(self):
        return self._get_dataloader(self.get_dataset('predict', self.test), shuffle=False)

    def predict_dataloader(self):
        return self._get_dataloader(self.get_dataset('predict', self.df.index), shuffle=False)

    def get_x_y(self, stage, device=None):
        loaders = {
            'train':    self.train_dataloader,
            'validate': self.val_dataloader,
            'test':     self.test_dataloader,
            'predict':  self.predict_dataloader,
        }

        dl = loaders[stage]()
        xs, ys = zip(*dl)
        x = torch.cat(xs, dim=0).detach()
        y = torch.cat(ys, dim=0).detach()
        if device is not None:
            x, y = x.to(device), y.to(device)
        return x, y

    ######## counterfactual generation ########
    def get_counterfactual_pairs(self, attr, conditionals=None):
        """Return (names, x_original, x_counterfactual) for an attribute intervention.
        Depends on the realization function of each dataset"""
        raise NotImplementedError

    def _cf_pool(self, attr, mode=None, conditionals=None):
        rng = np.random.default_rng(self.seed)
        train_pool, test_pool = self._base_pools()
        idx = filter_conditionals(self.df, test_pool, conditionals)
        # idx = filter_conditionals(self.df, self.test, conditionals)
        if mode is None:
            pool = np.asarray(idx)
        else:
            sub = self.df.loc[idx]
            pool = sub.index[sub[attr] == mode].to_numpy()
        return rng.permutation(pool)

    def counterfactuals(self, samples, attr, setup, R, size=None):
        """Counterfactual pairs"""
        K = setup.K
        x_origs, x_cfs = [], []
        for x in samples:
            if size is not None and len(x_origs) == size:
                break
            V = labeling(self.df, x, setup.attributes)
            x_cf = counterfactual_intervention(x, V, attr, K, R, seed=int(x))
            if x_cf is None:
                continue
            x_origs.append(x)
            x_cfs.append(x_cf)
        return x_origs, x_cfs

class GenericProbingDataModule(GenericDataModule):
    def __init__(self, dataset_config, out_features, batch_size,
                 seed, device, main_config, to_extract=None):
        super().__init__(
            dataset_config=dataset_config,
            out_features=out_features,
            batch_size=batch_size,
            seed=seed,
            device=device,)

        self.main_config = main_config
        self.to_extract = main_config.layers if to_extract is None else to_extract
        model = load_model(main_config.path, self.device)
        self.extractor = ActivationsExtractor(model, self.to_extract)

    def _get_dataloader(self, dataset, shuffle):

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            pin_memory=self.device == 'cuda',
            collate_fn=self.probing_collate
        )

    def probing_collate(self, batch):
        """
        Collate function that extracts activations on the fly.
        Input: batch of (x, y) from dataset
        Output: (activations, y)
        """
        x, y = zip(*batch)

        x = torch.stack([
            t if torch.is_tensor(t) else torch.as_tensor(t)     # needed to do this also to x bcause of adult dataset
            for t in x
        ]).to(self.device)

        y = torch.stack([
            t.clone().detach() if isinstance(t, torch.Tensor) else torch.tensor(t)
            for t in y
        ]).to(self.device)

        acts = self.extractor.extract(x, as_numpy=False, flatten=True)

        return acts, y

    def get_activations_counterfactual_pairs(self, attr, conditionals=None):
        names, x, x_cf = self.get_counterfactual_pairs(attr, conditionals)
        x_acts = self.extractor.extract(x, as_numpy=False, flatten=True)
        x_acts_cf = self.extractor.extract(x_cf, as_numpy=False, flatten=True)
        return names, x_acts, x_acts_cf

######## Dataset-specific datamodules ########
class XTRAINSDataModule(GenericProbingDataModule):
    def _base_pools(self):
        idx = self.df.index.to_numpy()
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(idx)
        n_test = int(0.2 * len(idx))
        return idx[n_test:], idx[:n_test]

    def get_counterfactual_pairs(self, attr, conditionals=None):
        configs = read_configs(self.dataset_config.configs_path,
                               datasets_path=str(DATASETS_PATH), as_dict=True)
        R = XTRAINSRealization(self.df, configs)
        transform = self._transform('predict')
        name_col = self.dataset_config.img_path_col

        samples = self._cf_pool(attr, 1, conditionals)
        x_origs, x_cfs = self.counterfactuals(samples, attr, XTRAINSSetup, R, len(self.test))
        if not x_origs:
            return [], torch.empty(0), torch.empty(0)

        names = self.df.loc[x_origs, name_col].tolist()
        orig = torch.stack([transform(render_in_mem(copy.deepcopy(R.config(x)))) for x in x_origs])
        cf = torch.stack([transform(x_cf) for x_cf in x_cfs])
        return names, orig, cf


class GTSRBDataModule(GenericProbingDataModule):
    def _base_pools(self):
        idx = self.df.index.to_numpy()
        train_pool = idx[self.df['train_data'] == 1]
        test_pool = idx[self.df['train_data'] == 0]
        return train_pool, test_pool

    def get_counterfactual_pairs(self, attr, conditionals=None):
        R = GTSRBRealization(self.df)
        transform = self._transform('predict')
        load_input = self.dataset_config.load_input
        name_col = self.dataset_config.img_path_col

        # every image with polygons annotated for the attr
        annotated = [name for name, polygons in R.polygons.get(attr, {}).items() if polygons]
        samples = self.df.index[self.df[name_col].isin(annotated)].to_numpy()
        samples = filter_conditionals(self.df, samples, conditionals)
        samples = np.random.default_rng(self.seed).permutation(samples)

        x_origs, x_cfs = self.counterfactuals(samples, attr, GTSRBSetup, R, len(self.test))
        if not x_origs:
            return [], torch.empty(0), torch.empty(0)

        names = self.df.loc[x_origs, name_col].tolist()
        orig = torch.stack([transform(load_input(self.df, x, self.dataset_config)) for x in x_origs])
        cf = torch.stack([transform(Image.fromarray(x_cf)) for x_cf in x_cfs])
        return names, orig, cf


class CUBDataModule(GenericProbingDataModule):
    def _base_pools(self):
        idx = self.df.index.to_numpy()
        train_pool = idx[self.df['train_data'] == 1]
        test_pool = idx[self.df['train_data'] == 0]
        return train_pool, test_pool

    def get_counterfactual_pairs(self, attr, conditionals=None):
        R = CUBRealization(self.df)
        transform = self._transform('predict')
        load_input = self.dataset_config.load_input
        name_col = self.dataset_config.img_path_col

        samples = self._cf_pool(attr, 1, conditionals)
        x_origs, x_cfs = self.counterfactuals(samples, attr, CUBSetup, R, len(self.test))
        if not x_origs:
            return [], torch.empty(0), torch.empty(0)

        names = self.df.loc[x_origs, name_col].tolist()
        orig = torch.stack([transform(load_input(self.df, x, self.dataset_config)) for x in x_origs])
        cf = torch.stack([transform(Image.fromarray(x_cf)) for x_cf in x_cfs])
        return names, orig, cf


class CelebaDataModule(GenericProbingDataModule):
    def _base_pools(self):
        idx = self.df.index.to_numpy()
        rng = np.random.default_rng(self.seed)
        idx = rng.permutation(idx)
        n_test = int(0.2 * len(idx))
        return idx[n_test:], idx[:n_test]

    def get_counterfactual_pairs(self, attr, conditionals=None):
        R = CelebaRealization(self.df, crop=170)
        transform = self._transform('predict')
        name_col = self.dataset_config.img_path_col
        images_path = self.dataset_config.images_path

        # to solve the double cropping problem
        cf_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        samples = self._cf_pool(attr, 0, conditionals)
        x_origs, x_cfs = self.counterfactuals(samples, attr, CelebASetup, R, size=len(self.test))
        if not x_origs:
            return [], torch.empty(0), torch.empty(0)

        names = self.df.loc[x_origs, name_col].tolist()
        orig = torch.stack([transform(Image.open(images_path / name).convert('RGB')) for name in names])
        cf = torch.stack([cf_transform(Image.fromarray((x_cf * 255).astype('uint8'))) for x_cf in x_cfs])
        return names, orig, cf


class AdultDataModule(GenericProbingDataModule):
    def _base_pools(self):
        idx = self.df.index.to_numpy()
        train_pool = idx[self.df['split'] == 'train']
        test_pool = idx[self.df['split'] == 'test']
        return train_pool, test_pool

    def get_counterfactual_pairs(self, attr, conditionals=None):
        R = AdultRealization(self.df)
        transform = self.dataset_config.transform

        if attr == "has_gain" or attr == "has_loss":
            samples = self._cf_pool(attr, 1, conditionals)
        else:
            samples = self._cf_pool(attr, 0, conditionals)

        x_origs, x_cfs = self.counterfactuals(samples, attr, AdultSetup, R, size=len(self.test))
        if not x_origs:
            return [], torch.empty(0), torch.empty(0)

        names = list(x_origs)
        orig = torch.tensor(transform(self.df.loc[x_origs]))
        cf = torch.tensor(transform(pd.DataFrame(x_cfs)))
        return names, orig, cf
