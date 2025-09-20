# fraud_poc_app.py
# Streamlit Fraud Detection POC – Full Interactive App

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, precision_recall_curve
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier, plot_importance
import shap
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors

st.set_page_config(page_title="Fraud Detection POC", layout="wide")
st.title("💳 Fraud Detection Proof of Concept")
st.write("Upload a transaction dataset and interactively explore model performance, business impact, and explainability.")

# ---------------- File Upload ----------------
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.subheader("Data Preview")
    st.dataframe(df.head())

    if "Class" not in df.columns:
        st.error("Dataset must contain a 'Class' column (0=legit, 1=fraud).")
    else:
        # ---------------- Data Prep ----------------
        # 1. Separate features (X) and target (y)
        #    - X contains all transaction features (e.g., anonymized PCA features, amount, time)
        #    - y contains the "Class" column: 0 = legitimate transaction, 1 = fraud
        X = df.drop("Class", axis=1)
        y = df["Class"]

        # 2. Split into training and test sets
        #    - test_size=0.2 means 20% of data used for evaluation
        #    - stratify=y ensures class ratio (fraud vs legit) is preserved in both sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # 3. Reset indices on X_test and y_test
        #    - Ensures they use simple 0-based indices so we can align them with SHAP values later
        X_test = X_test.reset_index(drop=True)
        y_test = y_test.reset_index(drop=True)

        # 4. Standardize numerical features
        #    - Scales features to mean=0, variance=1 (important for many ML algorithms)
        #    - Fit on training set, then transform both train & test for consistency
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # 5. Apply SMOTE (Synthetic Minority Oversampling Technique)
        #    - Balances the dataset by creating synthetic examples of minority class (fraud)
        #    - Prevents the model from being biased toward majority class (legit)
        smote = SMOTE(random_state=42)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

        # ---------------- Model Training ----------------
        # We use XGBoost (Extreme Gradient Boosting), a powerful tree-based ensemble algorithm
        # well-suited for tabular data and class-imbalanced problems like fraud detection.
        # XGBoost builds many decision trees sequentially, where each tree corrects
        # the errors of the previous one (gradient boosting).
        # The result is a highly accurate, robust model that can handle non-linear patterns.

        model = XGBClassifier(
            # Number of boosting rounds (trees) to build.
            # More trees = better fit, but too many can overfit. 200 is a good starting point for POC.
            n_estimators=200,

            # Maximum depth of each tree.
            # Higher depth allows learning more complex interactions, but can overfit.
            # A depth of 5 is a balanced choice for performance vs generalization.
            max_depth=5,

            # Step size shrinkage used in each boosting step.
            # Lower values (0.05) make learning slower but more precise,
            # preventing overfitting by taking smaller steps.
            learning_rate=0.05,

            # Subsampling of rows for each tree (stochastic gradient boosting).
            # Using <1.0 helps reduce overfitting and improves generalization.
            subsample=0.8,

            # Subsampling of features (columns) for each tree.
            # Encourages diversity among trees, reduces overfitting.
            colsample_bytree=0.8,

            # Random seed for reproducibility.
            random_state=42,

            # Evaluation metric - 'logloss' is standard for binary classification.
            eval_metric='logloss'
        )

        # Train the model on the resampled (balanced) training data.
        # This allows the model to learn equally from fraud and legitimate examples.
        model.fit(X_train_resampled, y_train_resampled)

        # Predict probabilities (not just classes) for the test set.
        # We'll use these probabilities with a dynamic threshold to control trade-offs
        # between recall (catching more fraud) and precision (reducing false alarms).
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

        # ---------------- Threshold Slider ----------------
        st.sidebar.subheader("⚙️ Adjust Decision Threshold")
        threshold = st.sidebar.slider("Fraud Probability Threshold", 0.0, 1.0, 0.5, 0.01)
        y_pred_thresholded = (y_pred_proba >= threshold).astype(int)

        # ---------------- Metrics & Confusion Matrix ----------------
        report_dict = classification_report(y_test, y_pred_thresholded, digits=4, output_dict=True)
        report_df = pd.DataFrame(report_dict).transpose()
        report_df['precision'] = report_df['precision'].apply(lambda x: f"{x:.4f}")
        report_df['recall'] = report_df['recall'].apply(lambda x: f"{x:.4f}")
        report_df['f1-score'] = report_df['f1-score'].apply(lambda x: f"{x:.4f}")
        report_df['support'] = report_df['support'].astype(int)

        cm = confusion_matrix(y_test, y_pred_thresholded)
        tn, fp, fn, tp = cm.ravel()

        confusion_html = f"""
        <table style="border-collapse: collapse; text-align: center; margin-top: 10px;">
          <tr style="background-color: #f2f2f2;">
            <th></th>
            <th title="Model predicted Not Fraud">Predicted 0 (Legit)</th>
            <th title="Model predicted Fraud">Predicted 1 (Fraud)</th>
          </tr>
          <tr>
            <th title="Actual legitimate transactions">Actual 0 (Legit)</th>
            <td title="True Negatives (TN): Legit transactions correctly classified">{tn}</td>
            <td title="False Positives (FP): Legit transactions wrongly flagged as fraud">{fp}</td>
          </tr>
          <tr>
            <th title="Actual fraudulent transactions">Actual 1 (Fraud)</th>
            <td title="False Negatives (FN): Fraud cases missed by the model">{fn}</td>
            <td title="True Positives (TP): Fraud cases correctly caught">{tp}</td>
          </tr>
        </table>
        """

        st.subheader(f"📊 Model Performance Metrics @ Threshold = {threshold:.2f}")
        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown("**Classification Report**")
            st.dataframe(report_df.style.background_gradient(cmap='Blues'))
            st.markdown("""
            **Column Definitions:**  
            - **Precision:** TP ÷ (TP+FP) – proportion of predicted fraud that was correct  
            - **Recall:** TP ÷ (TP+FN) – proportion of actual fraud caught  
            - **F1-Score:** Balance between precision and recall  
            - **Support:** Number of samples in this class  
            """)

        with col2:
            st.markdown("**Confusion Matrix (Hover for Definitions)**")
            st.markdown(confusion_html, unsafe_allow_html=True)

        # ---------------- ROC Curve ----------------
        fpr, tpr, roc_thresholds = roc_curve(y_test, y_pred_proba)
        closest_idx = np.argmin(np.abs(roc_thresholds - threshold))
        selected_fpr, selected_tpr = fpr[closest_idx], tpr[closest_idx]

        fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
        ax_roc.plot(fpr, tpr, label="ROC Curve", color="blue")
        ax_roc.plot([0, 1], [0, 1], "k--", label="Random Guess")
        ax_roc.scatter(selected_fpr, selected_tpr, color="red", s=80, label=f"Threshold={threshold:.2f}")
        ax_roc.annotate(f"TPR={selected_tpr:.2f}\nFPR={selected_fpr:.2f}",
                        (selected_fpr, selected_tpr),
                        textcoords="offset points", xytext=(10, -15), fontsize=9,
                        bbox=dict(boxstyle="round,pad=0.3", fc="yellow", alpha=0.5))
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate (Recall)")
        ax_roc.set_title("ROC Curve with Current Threshold")
        ax_roc.legend(loc="lower right")
        st.pyplot(fig_roc)

        # ---------------- Precision-Recall Curve ----------------
        precision, recall, pr_thresholds = precision_recall_curve(y_test, y_pred_proba)
        pr_idx = np.argmin(np.abs(pr_thresholds - threshold)) if len(pr_thresholds) > 0 else 0

        fig_pr, ax_pr = plt.subplots(figsize=(6, 5))
        ax_pr.plot(recall, precision, color="purple", label="Precision-Recall Curve")
        ax_pr.scatter(recall[pr_idx], precision[pr_idx], color="red", s=80, label=f"Threshold={threshold:.2f}")
        ax_pr.annotate(f"P={precision[pr_idx]:.2f}\nR={recall[pr_idx]:.2f}",
                       (recall[pr_idx], precision[pr_idx]),
                       textcoords="offset points", xytext=(10, -15), fontsize=9,
                       bbox=dict(boxstyle="round,pad=0.3", fc="yellow", alpha=0.5))
        ax_pr.set_xlabel("Recall")
        ax_pr.set_ylabel("Precision")
        ax_pr.set_title("Precision-Recall Curve with Current Threshold")
        ax_pr.legend(loc="upper right")
        st.pyplot(fig_pr)

        # ---------------- Business Impact KPIs ----------------
        # This section translates model predictions into financial terms that stakeholders care about.
        # By converting True Positives (TP), False Positives (FP), and False Negatives (FN)
        # into dollar amounts, we can show:
        #   - How much money the model saves by catching fraud
        #   - How much potential loss is left on the table
        #   - The cost of investigating flagged transactions
        #   - The net business value (ROI) of using the model

        st.subheader("💼 Business Impact Estimates")

        # Sidebar inputs for key business assumptions:
        # Avg Loss per Fraud Case: Estimated $ impact of each fraud case (e.g., $1,500 per missed case)
        # Review Cost per Case: Operational cost of investigating each flagged transaction
        avg_loss_per_fraud = st.sidebar.number_input("Avg Loss per Fraud Case ($)", value=1500, step=100)
        review_cost_per_case = st.sidebar.number_input("Investigation Cost per Case ($)", value=20, step=1)

        # Calculate estimated dollars saved by catching fraud (True Positives)
        fraud_dollars_prevented = tp * avg_loss_per_fraud

        # Calculate dollars lost due to missed fraud cases (False Negatives)
        fraud_dollars_missed = fn * avg_loss_per_fraud

        # Calculate cost of investigating all flagged transactions (both real fraud (TP) + false alarms (FP))
        investigation_cost = (tp + fp) * review_cost_per_case

        # Net savings = Fraud prevented - Investigation cost
        net_savings = fraud_dollars_prevented - investigation_cost

        # Display KPIs in four columns with icons
        colkpi1, colkpi2, colkpi3, colkpi4 = st.columns(4)
        colkpi1.metric("💰 Fraud $ Prevented", f"${fraud_dollars_prevented:,.0f}")
        colkpi2.metric("⚠️ Fraud $ Missed", f"${fraud_dollars_missed:,.0f}")
        colkpi3.metric("📑 Investigation Cost", f"${investigation_cost:,.0f}")
        colkpi4.metric(
            "📈 Net Savings",
            f"${net_savings:,.0f}",
            delta=f"{net_savings / fraud_dollars_prevented * 100:.1f}%" if fraud_dollars_prevented > 0 else None
        )

        # Explanation section for stakeholders:
        st.markdown("""
        **Interpretation:**  
        - **Fraud $ Prevented:** Dollars saved by catching fraud (True Positives).  
        - **Fraud $ Missed:** Potential loss from missed fraud cases (False Negatives).  
        - **Investigation Cost:** Labor cost of reviewing all flagged transactions (TP + FP).  
        - **Net Savings:** True bottom-line benefit (Fraud Prevented − Investigation Cost).  

        This allows leadership to tune the decision threshold based on ROI:
        - Lower threshold → catch more fraud (↑ Recall) but increase workload (↑ FP, ↑ cost).
        - Higher threshold → reduce workload (↓ FP) but miss more fraud (↓ Recall, ↑ fraud loss).
        """)


        # ---------------- PDF Report Download ----------------
        def generate_pdf_report():
            buffer = BytesIO()
            styles = getSampleStyleSheet()
            doc = SimpleDocTemplate(buffer, pagesize=letter)
            elements = []

            elements.append(Paragraph(f"Fraud Detection POC – Report (Threshold = {threshold:.2f})", styles['Title']))
            elements.append(Spacer(1, 12))

            elements.append(Paragraph("<b>Classification Report</b>", styles['Heading2']))
            table_data = [["Class", "Precision", "Recall", "F1-Score", "Support"]] + report_df.reset_index().values.tolist()
            t = Table(table_data)
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)
            ]))
            elements.append(t)
            elements.append(Spacer(1, 12))

            elements.append(Paragraph("<b>Confusion Matrix</b>", styles['Heading2']))
            cm_table = Table([
                ["", "Predicted 0 (Legit)", "Predicted 1 (Fraud)"],
                ["Actual 0 (Legit)", f"{tn} (TN)", f"{fp} (FP)"],
                ["Actual 1 (Fraud)", f"{fn} (FN)", f"{tp} (TP)"]
            ])
            cm_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)
            ]))
            elements.append(cm_table)
            elements.append(Spacer(1, 12))

            elements.append(Paragraph("<b>Business Impact</b>", styles['Heading2']))
            kpi_table = Table([
                ["Metric", "Value"],
                ["Fraud $ Prevented", f"${fraud_dollars_prevented:,.0f}"],
                ["Fraud $ Missed", f"${fraud_dollars_missed:,.0f}"],
                ["Investigation Cost", f"${investigation_cost:,.0f}"],
                ["Net Savings", f"${net_savings:,.0f}"]
            ], colWidths=[200, 200])
            kpi_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
                ('ALIGN', (1, 1), (-1, -1), 'RIGHT')
            ]))
            elements.append(kpi_table)

            doc.build(elements)
            buffer.seek(0)
            return buffer

        pdf_buffer = generate_pdf_report()
        st.download_button(
            label="📄 Download Current Report as PDF",
            data=pdf_buffer,
            file_name=f"fraud_detection_report_threshold_{threshold:.2f}.pdf",
            mime="application/pdf"
        )

        # ---------------- Feature Importance ----------------
        st.subheader("🔑 Top Predictive Features")
        fig_imp, ax_imp = plt.subplots(figsize=(8, 5))
        plot_importance(model, max_num_features=10, importance_type="weight", ax=ax_imp)
        st.pyplot(fig_imp)

        # ---------------- SHAP Explainability ----------------
        st.subheader("🔍 Explainability (SHAP)")
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_scaled)

        st.write("### Global Feature Importance (SHAP)")
        fig_shap_summary = plt.figure()
        shap.summary_plot(shap_values, X_test, feature_names=X.columns, plot_type="bar", show=False)
        st.pyplot(fig_shap_summary)

        st.write("### Local Explanation for First Fraudulent Transaction")
        fraud_rows = y_test[y_test == 1].index
        if len(fraud_rows) > 0:
            first_row = fraud_rows[0]
            shap.force_plot(
                explainer.expected_value,
                shap_values[first_row],
                X_test.iloc[first_row],
                matplotlib=True,
                show=False
            )
            fig_local = plt.gcf()
            st.pyplot(fig_local)
        else:
            st.info("No fraudulent transactions found in the test set.")

else:
    st.info("Upload the Kaggle credit card fraud dataset to begin.")
