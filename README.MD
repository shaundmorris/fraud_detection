# 💳 Fraud Detection Proof of Concept (POC)

This project demonstrates a **production-grade fraud detection pipeline** with:
- **XGBoost model** + SMOTE for handling class imbalance
- **Interactive Streamlit app** for model exploration
- **Dynamic threshold slider** to tune precision/recall trade-offs
- **ROC & Precision-Recall curves** with threshold markers
- **Business impact KPIs** (fraud $ prevented, investigation cost, net savings)
- **Explainability** using SHAP (global + local force plots)
- **One-click PDF report generator**

---

## 🚀 Features

- **Upload Dataset**: Works with Kaggle Credit Card Fraud dataset (`creditcard.csv`)
- **Train & Evaluate Model**: Automatic preprocessing, scaling, and oversampling
- **Interactive Dashboard**: Adjust decision threshold and watch metrics update
- **Business ROI**: See financial impact of threshold choices in real-time
- **Downloadable Report**: Save metrics, confusion matrix, and KPIs as PDF

---

## 📦 Setup

```
git clone https://github.com/yourusername/fraud-detection-poc.git
cd fraud-detection-poc

# Create virtualenv (optional but recommended)
python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app/fraud_poc_app.py
```

🐳 Docker (Optional)
```
docker build -t fraud-detection-poc .
docker run -p 8501:8501 fraud-detection-poc
```
📜 License

MIT License – feel free to use, improve, and contribute.

🤝 Contributing

PRs and issues welcome! Open a PR if you’d like to add new features (e.g., deep learning models, cloud deployment examples).

# Production-ize Checklist

- [ ] IaC (Terraform/CloudFormation/Bicep) for repeatable envs.
- [ ] WAF rules (OWASP top 10, rate limiting).
- [ ] ALB/Ingress sticky sessions enabled.
- [ ] Log retention policy + SIEM forwarding (CloudWatch → Security Lake/Splunk).
- [ ] Model versioning notes in release tags.
- [ ] DR plan (multi-AZ ECS service, backups of config/secrets).
- [ ] Run DAST/SAST in CI (CodeQL, Trivy image scan).