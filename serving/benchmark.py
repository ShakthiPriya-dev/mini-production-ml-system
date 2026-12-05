"""Local repeated-request benchmark. Start API separately before running this."""
import argparse
import time
import numpy as np
import requests

SAMPLE = {"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No",
"tenure":12,"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic",
"OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No",
"StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month",
"PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":85.5,"TotalCharges":1026.0}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--url",default="http://127.0.0.1:8000/predict"); p.add_argument("--requests",type=int,default=300); a=p.parse_args()
    # Warm-up calls are excluded from measurement.
    for _ in range(10): requests.post(a.url,json=SAMPLE,timeout=10).raise_for_status()
    durations=[]
    for _ in range(a.requests):
        t=time.perf_counter(); r=requests.post(a.url,json=SAMPLE,timeout=10); r.raise_for_status(); durations.append((time.perf_counter()-t)*1000)
    print({"requests":a.requests,"p50_ms":float(np.percentile(durations,50)),"p95_ms":float(np.percentile(durations,95)),"p99_ms":float(np.percentile(durations,99)),"mean_ms":float(np.mean(durations))})
if __name__ == "__main__": main()
