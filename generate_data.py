from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)

def generate(n, seed):
    rng = np.random.default_rng(seed)
    trans = np.array([[.96,.04,0],[.03,.94,.03],[0,.05,.95]])
    means = np.array([[48,.20],[55,.35],[62,.50]])
    covs = [np.array([[3,.02],[.02,.003]]),
            np.array([[4,.03],[.03,.004]]),
            np.array([[3.5,.02],[.02,.003]])]
    states = np.zeros(n, dtype=int)
    for i in range(1,n):
        states[i] = rng.choice(3, p=trans[states[i-1]])
    vals = np.vstack([rng.multivariate_normal(means[s], covs[s]) for s in states])
    return pd.DataFrame({"timestamp":pd.date_range("2025-01-01", periods=n, freq="s"),
                         "temperature":vals[:,0], "vibration":np.maximum(vals[:,1],.01),
                         "is_anomaly":0})

if __name__ == "__main__":
    normal = generate(5000,42)
    test = generate(2500,123)
    rng = np.random.default_rng(124)
    for a,b in [(450,520),(1100,1180),(1850,1930)]:
        test.loc[a:b-1,"temperature"] += rng.normal(18,3,b-a)
        test.loc[a:b-1,"vibration"] += rng.normal(.55,.08,b-a)
        test.loc[a:b-1,"is_anomaly"] = 1
    normal.to_csv(DATA/"normal_sensor_data.csv",index=False)
    test.to_csv(DATA/"test_sensor_data.csv",index=False)
    print("Generated normal and test sensor CSV files.")
