"""Compute simple PSI for incoming batch features against training reference."""
import argparse, json
import numpy as np
import pandas as pd

EPS=1e-6

def psi(expected, actual):
    e=np.asarray(expected,dtype=float); a=np.asarray(actual,dtype=float)
    e=e/e.sum(); a=a/a.sum()
    return float(np.sum((a-e)*np.log((a+EPS)/(e+EPS))))

def main():
    p=argparse.ArgumentParser(); p.add_argument("--input",required=True); a=p.parse_args()
    ref=json.load(open("artifacts/drift_reference.json")); df=pd.read_csv(a.input); report={}
    for col, spec in ref.items():
        if col not in df: continue
        if spec["type"]=="numeric":
            edges=np.asarray(spec["bin_edges"],dtype=float)
            expected=np.asarray(spec["counts"],dtype=float)
            if len(edges)<2 or len(expected)==0: continue
            vals=pd.to_numeric(df[col],errors="coerce").dropna()
            actual,_=np.histogram(vals,bins=edges)
            # Include incoming values outside the reference range in edge bins.
            actual[0] += int((vals < edges[0]).sum())
            actual[-1] += int((vals > edges[-1]).sum())
            if actual.sum(): report[col]=psi(expected,actual)
        else:
            base=spec["counts"]; cats=list(base); incoming=df[col].fillna("__MISSING__").astype(str).value_counts(normalize=True)
            expected=[base.get(k,0) for k in cats]+[EPS]
            actual=[incoming.get(k,0) for k in cats]+[incoming[~incoming.index.isin(cats)].sum()]
            report[col]=psi(expected,actual)
    print(json.dumps({"feature_psi":report,"alert_features_over_0_2":[k for k,v in report.items() if v>0.2],"alert_rule":"PSI > 0.20 indicates investigation; > 0.25 indicates material drift"},indent=2))
if __name__=="__main__": main()
