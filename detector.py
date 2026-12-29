from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT/"data", ROOT/"outputs"
OUT.mkdir(exist_ok=True)
FEATURES = ["temperature","vibration"]
WINDOW, STEP = 50, 10

def scores_for_windows(model, array):
    scores, spans = [], []
    for start in range(0, len(array)-WINDOW+1, STEP):
        end = start+WINDOW
        scores.append(model.score(array[start:end])/WINDOW)
        spans.append((start,end))
    return np.asarray(scores), spans

def select_model(train):
    rows, best, best_bic = [], None, np.inf
    n,d = train.shape
    for k in (2,3,4,5):
        hmm = GaussianHMM(n_components=k, covariance_type="full",
                          n_iter=300, tol=1e-3, random_state=42, min_covar=1e-4)
        hmm.fit(train)
        ll = hmm.score(train)
        # Approximate parameter count for a full-covariance Gaussian HMM.
        params = (k-1) + k*(k-1) + k*d + k*d*(d+1)/2
        bic = -2*ll + params*np.log(n)
        rows.append({"hidden_states":k,"log_likelihood":float(ll),
                     "bic":float(bic),"converged":bool(hmm.monitor_.converged)})
        if bic < best_bic:
            best, best_bic = hmm, bic
    return best, rows

def main():
    train_df = pd.read_csv(DATA/"normal_sensor_data.csv")
    test_df = pd.read_csv(DATA/"test_sensor_data.csv")
    for frame in (train_df,test_df):
        frame[FEATURES] = frame[FEATURES].apply(pd.to_numeric,errors="coerce")
        frame.dropna(subset=FEATURES,inplace=True)

    scaler = StandardScaler()
    train = scaler.fit_transform(train_df[FEATURES])
    test = scaler.transform(test_df[FEATURES])
    model, selection = select_model(train)

    train_scores, _ = scores_for_windows(model,train)
    test_scores, spans = scores_for_windows(model,test)
    threshold = float(np.quantile(train_scores,.01))
    window_flags = test_scores < threshold
    row_flags = np.zeros(len(test_df),dtype=bool)
    for (start,end), flag in zip(spans,window_flags):
        if flag:
            row_flags[start:end] = True

    actual = test_df["is_anomaly"].astype(int).to_numpy()
    predicted = row_flags.astype(int)
    metrics = {
        "selected_hidden_states":int(model.n_components),
        "selection_method":"Lowest approximate BIC among 2, 3, 4, 5 states",
        "threshold":threshold,
        "threshold_rule":"1st percentile of normal training window mean log-likelihood",
        "window_size":WINDOW,"window_step":STEP,
        "precision":float(precision_score(actual,predicted,zero_division=0)),
        "recall":float(recall_score(actual,predicted,zero_division=0)),
        "f1":float(f1_score(actual,predicted,zero_division=0)),
        "confusion_matrix_tn_fp_fn_tp":confusion_matrix(actual,predicted).ravel().tolist(),
        "model_selection":selection
    }
    result = test_df.copy()
    result["anomaly_detected"] = predicted
    result.to_csv(OUT/"detected_anomalies.csv",index=False)
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2))
    joblib.dump({"model":model,"scaler":scaler,"features":FEATURES,
                 "threshold":threshold,"window_size":WINDOW,"window_step":STEP},
                OUT/"hmm_detector.joblib")

    x = np.arange(len(test_df))
    fig, axes = plt.subplots(2,1,figsize=(14,8),sharex=True)
    for ax, col in zip(axes,FEATURES):
        ax.plot(x,test_df[col],linewidth=.8,label=col)
        ax.fill_between(x,test_df[col].min(),test_df[col].max(),
                        where=predicted.astype(bool),color="red",alpha=.22,
                        label="Detected anomaly")
        ax.fill_between(x,test_df[col].min(),test_df[col].max(),
                        where=actual.astype(bool),color="green",alpha=.10,
                        label="Known anomaly")
        ax.set_ylabel(col); ax.legend(); ax.grid(alpha=.2)
    axes[-1].set_xlabel("Time step")
    fig.suptitle("Gaussian HMM Sensor Anomaly Detection")
    fig.tight_layout()
    fig.savefig(OUT/"anomaly_visualization.png",dpi=160)
    plt.close(fig)
    print(json.dumps(metrics,indent=2))
    print("Outputs saved in:",OUT)

if __name__ == "__main__":
    main()
