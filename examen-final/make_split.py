"""Genera el hold-out de test (20%) agrupado por propiedad. Se corre UNA vez."""
from sklearn.model_selection import GroupShuffleSplit
from common import *

d = load_clean()
g = groups(d)
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED).split(d, groups=g))
DATA.mkdir(exist_ok=True)
d.iloc[tr].to_csv(DATA / "train.csv", index=False)
d.iloc[te].to_csv(DATA / "test.csv", index=False)
print(f"train={len(tr)}  test={len(te)}  (total limpio={len(d)})")
