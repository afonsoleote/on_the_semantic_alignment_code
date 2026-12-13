import json
import numpy as np

class AdultPreprocessor:
    CONTINUOUS = ['age', 'education-num', 'capital-gain', 'capital-loss', 'hours-per-week']
    NOMINAL = ['workclass', 'marital-status', 'occupation', 'relationship',
               'race', 'sex', 'native-country']

    def __init__(self, encodings, scaler=None):
        self.encodings = encodings
        self.scaler = scaler
        self.nominal = [c for c in self.NOMINAL]

    def fit(self, df):
        cont = df[self.CONTINUOUS].astype(float).values
        self.scaler = {'mean': cont.mean(axis=0).tolist(),
                       'std': (cont.std(axis=0) + 1e-8).tolist()}
        return self

    def transform(self, df):
        cont = df[self.CONTINUOUS].astype(float).values
        cont = (cont - np.array(self.scaler['mean'])) / np.array(self.scaler['std'])
        onehots = []
        for col in self.nominal:
            n = len(self.encodings[col])
            oh = np.zeros((len(df), n), dtype=float)
            oh[np.arange(len(df)), df[col].values.astype(int)] = 1.0
            onehots.append(oh)
        return np.concatenate([cont] + onehots, axis=1).astype('float32')

    @property
    def in_dim(self):
        return len(self.CONTINUOUS) + sum(len(self.encodings[c]) for c in self.nominal)

    def save(self, path):
        with open(path, 'w') as f:
            json.dump({'encodings': self.encodings, 'scaler': self.scaler,
                       'nominal': self.nominal}, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            state = json.load(f)
        obj = cls(state['encodings'], state['scaler'])
        obj.nominal = state['nominal']
        return obj