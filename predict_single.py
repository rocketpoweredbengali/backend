import joblib
import pandas as pd

# load model
model = joblib.load("pcos_output/best_model.pkl")

# example patient: replace values with real lab numbers
patient = pd.DataFrame([{
    "I beta-HCG(mIU/mL)": 10.0,
    "II beta-HCG(mIU/mL)": 10.0,
    "AMH(ng/mL)": 5.4
}])

pred = model.predict(patient)        # 0 or 1
prob = model.predict_proba(patient)[:,1]  # probability of PCOS

print("Prediction (0=No, 1=Yes):", int(pred[0]))
print("PCOS probability:", float(prob[0]))
