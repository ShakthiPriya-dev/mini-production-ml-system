from fastapi.testclient import TestClient
from serving.app import app

SAMPLE = {"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No","tenure":12,
"PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic","OnlineSecurity":"No",
"OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No","StreamingTV":"Yes","StreamingMovies":"Yes",
"Contract":"Month-to-month","PaperlessBilling":"Yes","PaymentMethod":"Electronic check","MonthlyCharges":85.5,"TotalCharges":1026.0}

def test_health_and_prediction():
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        response=client.post("/predict",json=SAMPLE)
        assert response.status_code == 200
        body=response.json()
        assert 0 <= body["churn_probability"] <= 1
        assert isinstance(body["predicted_churn"], bool)

def test_rejects_malformed_payload():
    with TestClient(app) as client:
        response=client.post("/predict",json={"tenure":-5})
        assert response.status_code == 422
