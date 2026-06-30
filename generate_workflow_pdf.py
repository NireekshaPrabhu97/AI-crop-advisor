from datetime import datetime
from pathlib import Path
import textwrap


OUT = Path("AI_Crop_Advisor_Workflow_Interview_Guide.pdf")


class SimplePDF:
    def __init__(self, path):
        self.path = Path(path)
        self.pages = []
        self.current = []
        self.y = 800
        self.left = 54
        self.width = 504
        self.page_no = 0
        self.new_page()

    def _escape(self, text):
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    def new_page(self):
        if getattr(self, "current", None):
            self._footer()
            self.pages.append(self.current)
        self.current = []
        self.page_no += 1
        self.y = 800
        if self.page_no == 1:
            self.text("AI Crop Advisor", 54, 806, 22, "B")
            self.text("Workflow, Technical Terms, and Interview Questions", 54, 778, 14, "B")
            self.text(f"Generated: {datetime.now().strftime('%d %b %Y')}", 54, 758, 9)
            self.line(54, 744, 558, 744)
            self.y = 720
        else:
            self.text("AI Crop Advisor - Workflow Guide", 54, 812, 10, "B")
            self.line(54, 800, 558, 800)
            self.y = 780

    def _footer(self):
        self.line(54, 44, 558, 44)
        self.text(f"Page {self.page_no}", 510, 28, 8)

    def line(self, x1, y1, x2, y2):
        self.current.append(f"{x1:.2f} {y1:.2f} m {x2:.2f} {y2:.2f} l S")

    def text(self, text, x, y, size=10, font="R"):
        font_name = {"R": "F1", "B": "F2", "I": "F3"}.get(font, "F1")
        self.current.append(f"BT /{font_name} {size} Tf {x:.2f} {y:.2f} Td ({self._escape(text)}) Tj ET")

    def ensure(self, needed):
        if self.y - needed < 60:
            self.new_page()

    def para(self, text, size=10, indent=0, gap=8, font="R", width_chars=None):
        width_chars = width_chars or max(45, int((self.width - indent) / (size * 0.48)))
        lines = []
        for raw in str(text).split("\n"):
            if not raw.strip():
                lines.append("")
            else:
                lines.extend(textwrap.wrap(raw, width=width_chars, break_long_words=False))
        self.ensure(len(lines) * (size + 3) + gap)
        for line in lines:
            if line:
                self.text(line, self.left + indent, self.y, size, font)
            self.y -= size + 3
        self.y -= gap

    def heading(self, text, level=1):
        size = 15 if level == 1 else 12
        gap = 10 if level == 1 else 7
        self.ensure(32)
        self.text(text, self.left, self.y, size, "B")
        self.y -= size + gap

    def bullet(self, text, size=10):
        self.para("- " + text, size=size, indent=12, gap=2)

    def numbered(self, n, text, size=10):
        self.para(f"{n}. {text}", size=size, indent=12, gap=2)

    def write(self):
        if self.current:
            self._footer()
            self.pages.append(self.current)
            self.current = []

        objects = []
        def add(obj):
            objects.append(obj)
            return len(objects)

        font1 = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        font2 = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
        font3 = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique >>")
        page_ids = []
        content_ids = []

        for page in self.pages:
            stream = "\n".join(page)
            content_ids.append(add(f"<< /Length {len(stream.encode('latin-1'))} >>\nstream\n{stream}\nendstream"))
            page_ids.append(None)

        pages_id_placeholder = len(objects) + len(self.pages) + 1
        for i, content_id in enumerate(content_ids):
            page_ids[i] = add(
                f"<< /Type /Page /Parent {pages_id_placeholder} 0 R /MediaBox [0 0 612 842] "
                f"/Resources << /Font << /F1 {font1} 0 R /F2 {font2} 0 R /F3 {font3} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            )

        kids = " ".join(f"{pid} 0 R" for pid in page_ids)
        pages_id = add(f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>")
        catalog_id = add(f"<< /Type /Catalog /Pages {pages_id} 0 R >>")

        assert pages_id == pages_id_placeholder

        body = ["%PDF-1.4\n"]
        offsets = [0]
        for i, obj in enumerate(objects, start=1):
            offsets.append(sum(len(part.encode("latin-1")) for part in body))
            body.append(f"{i} 0 obj\n{obj}\nendobj\n")
        xref = sum(len(part.encode("latin-1")) for part in body)
        body.append(f"xref\n0 {len(objects) + 1}\n")
        body.append("0000000000 65535 f \n")
        for off in offsets[1:]:
            body.append(f"{off:010d} 00000 n \n")
        body.append(f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\nstartxref\n{xref}\n%%EOF")
        self.path.write_bytes("".join(body).encode("latin-1"))


def build_pdf():
    pdf = SimplePDF(OUT)

    pdf.heading("1. Project Overview")
    pdf.para(
        "AI Crop Advisor is a Streamlit based machine learning application. It takes soil, climate, "
        "and location inputs and returns a recommended crop, predicted yield, agro-climatic zone, "
        "explainability output, what-if analysis, and practical recommendations."
    )
    for item in [
        "Main app file: app.py",
        "Training notebook: crop_yield_recommendation.ipynb",
        "Saved models: models/",
        "Result charts and SHAP reports: results/",
        "Prediction history: data_logs/ and prediction_logs/",
    ]:
        pdf.bullet(item)

    pdf.heading("2. End-to-End Workflow")
    workflow = [
        "User enters inputs: Nitrogen, Phosphorus, Potassium, Moisture, Temperature, Humidity, Soil Type, and State.",
        "The app normalizes and engineers features such as Temp_norm, Temp_x_Hum, Soil_Fertility_Index, and Moisture_x_N.",
        "KMeans predicts the agro-zone from soil and climate variables.",
        "Label encoders convert text values such as crop, soil, state, and agro-zone into numeric codes.",
        "The classification preprocessing pipeline prepares the crop recommendation input.",
        "LightGBM, ExtraTrees, or CatBoost predicts the most suitable crop and confidence score.",
        "The regression feature set is prepared in the same order used during training.",
        "The LightGBM regressor predicts expected yield.",
        "SHAP explains which features pushed the yield prediction up or down.",
        "Counterfactual analysis changes controllable features to estimate possible yield improvement.",
        "The dashboard shows charts, recommendations, downloadable reports, and optional prediction history logging.",
    ]
    for i, step in enumerate(workflow, 1):
        pdf.numbered(i, step)

    pdf.heading("3. Simple Workflow Diagram")
    pdf.para(
        "Input Data -> Feature Engineering -> Agro-Zone Clustering -> Encoding and Preprocessing -> "
        "Crop Classification -> Yield Regression -> SHAP Explainability -> Counterfactual Analysis -> "
        "Recommendations and Report"
    )

    pdf.heading("4. Models Used")
    for item in [
        "LightGBM Classifier: best crop classification model saved as lightgbm_class.pkl.",
        "ExtraTrees Classifier: alternate crop classification model saved as extratrees_class.pkl.",
        "CatBoost Classifier: alternate crop classification model saved as catboost_class.pkl.",
        "LightGBM Regressor: yield prediction model saved as lightgbm_regressor_optuna.pkl.",
        "KMeans: clustering model used to assign agro-climatic zones.",
    ]:
        pdf.bullet(item)

    pdf.heading("5. Important Project Metrics")
    for item in [
        "Classification metadata reports 7 crop classes, 12 classification features, 360724 training samples, and 652288 test samples.",
        "Classification metadata identifies LightGBM as the best model with accuracy about 0.99996 in the saved metadata.",
        "The older comparison CSV shows LightGBM accuracy 0.92271, ExtraTrees accuracy 0.87988, and CatBoost accuracy 0.38738.",
        "Regression metadata reports 14 regression features and a LightGBM regressor trained with Optuna tuning.",
        "Regression performance: R2 about 0.5944, RMSE about 16.26, and MAE about 2.46.",
    ]:
        pdf.bullet(item)

    pdf.heading("6. Technical Words Explained")
    terms = [
        ("Streamlit", "A Python framework for building interactive web dashboards quickly."),
        ("Machine Learning", "A method where a computer learns patterns from data and uses them for prediction."),
        ("Dataset", "A structured collection of records used for training or testing a model."),
        ("Feature", "An input variable used by a model, such as Nitrogen or Temperature."),
        ("Target", "The value the model tries to predict, such as crop name or yield."),
        ("Classification", "A prediction task where the output is a category, such as Rice or Wheat."),
        ("Regression", "A prediction task where the output is a number, such as expected yield."),
        ("LightGBM", "A fast gradient boosting algorithm that builds many decision trees for prediction."),
        ("ExtraTrees", "An ensemble model that builds many randomized decision trees and combines their results."),
        ("CatBoost", "A boosting algorithm that handles categorical data well and is often strong on tabular datasets."),
        ("KMeans", "An unsupervised clustering algorithm that groups similar records into clusters."),
        ("Agro-Zone", "An agricultural region group based on soil and climate characteristics."),
        ("Label Encoding", "Converting text categories into numeric labels so a model can use them."),
        ("Preprocessing", "Cleaning, transforming, scaling, or arranging data before model prediction."),
        ("Feature Engineering", "Creating useful new inputs from existing inputs to improve model performance."),
        ("Normalization", "Scaling numeric values into a consistent range."),
        ("Data Leakage", "Accidentally using information during training or prediction that would not be available in real use."),
        ("Confidence Score", "The model's estimated probability for the selected class."),
        ("Predict Proba", "A method that returns probabilities for each possible class."),
        ("SHAP", "An explainability method that estimates how much each feature contributes to a prediction."),
        ("Counterfactual Analysis", "A what-if method that changes inputs to see how the prediction would change."),
        ("Optuna", "A hyperparameter tuning library that searches for better model settings."),
        ("Hyperparameters", "Settings chosen before training, such as learning rate or max depth."),
        ("R2 Score", "A regression metric showing how much target variation the model explains."),
        ("RMSE", "Root Mean Squared Error; penalizes large prediction errors strongly."),
        ("MAE", "Mean Absolute Error; average absolute difference between predicted and actual values."),
        ("MAPE", "Mean Absolute Percentage Error; error as a percentage, but unstable when actual values are near zero."),
        ("Pickle/PKL", "A Python file format used here to save trained models and encoders."),
        ("Joblib", "A Python library commonly used to load and save machine learning models."),
        ("Plotly", "A visualization library used for interactive charts."),
        ("Cache Resource", "Streamlit caching that avoids reloading heavy objects like models on every interaction."),
    ]
    for term, meaning in terms:
        pdf.para(f"{term}: {meaning}", size=9, gap=2)

    pdf.heading("7. Feature Meanings")
    features = [
        ("Nitrogen", "Nutrient needed for leaf and stem growth."),
        ("Phosphorus", "Nutrient important for root development and energy transfer."),
        ("Potassium", "Nutrient that supports water regulation, disease resistance, and crop quality."),
        ("Moisture", "Amount of water present in soil."),
        ("Temperature", "Environmental heat level affecting crop growth."),
        ("Humidity", "Amount of water vapor in the air."),
        ("Temp_norm", "Temperature converted into a normalized scale."),
        ("Temp_x_Hum", "Interaction feature combining temperature and humidity."),
        ("Soil_Fertility_Index", "Engineered score representing nutrient richness."),
        ("Moisture_x_N", "Interaction feature combining soil moisture and nitrogen."),
        ("SoilFertility_x_Phosphorus", "Interaction feature combining fertility score and phosphorus."),
        ("SoilType_Code", "Numeric form of the selected soil type."),
        ("State_Code", "Numeric form of the selected state or region."),
        ("Agro_Label_Code", "Numeric form of the predicted agro-zone label."),
    ]
    for term, meaning in features:
        pdf.para(f"{term}: {meaning}", size=9, gap=2)

    pdf.heading("8. Interview Questions and Answers")
    qa = [
        ("What problem does this project solve?", "It recommends a suitable crop and predicts expected yield using soil, climate, and location inputs."),
        ("Why are there both classification and regression models?", "Crop recommendation is a classification task because the output is a crop category. Yield prediction is regression because the output is numeric."),
        ("Why is feature engineering used?", "It creates stronger input signals, such as nutrient interactions and soil fertility indicators, that help models learn better patterns."),
        ("Why is KMeans used?", "It groups similar soil-climate conditions into agro-zones, which become useful context for crop and yield prediction."),
        ("Why are label encoders needed?", "Models require numeric inputs, so text categories such as soil type and state are converted into numbers."),
        ("Why is the same training feature order important during prediction?", "Most ML models expect columns in the same order used during training. A wrong order can produce wrong predictions."),
        ("What is SHAP used for?", "SHAP explains how each feature influenced the predicted yield, making the model more transparent."),
        ("What is counterfactual analysis?", "It answers what-if questions, such as how yield may change if moisture or nitrogen increases."),
        ("Which models are used for crop prediction?", "LightGBM, ExtraTrees, and CatBoost classifiers."),
        ("Which model predicts yield?", "A LightGBM regressor tuned with Optuna."),
        ("What is model confidence?", "It is the probability assigned by the classifier to the recommended crop."),
        ("What is overfitting?", "Overfitting happens when a model memorizes training data and performs poorly on new data."),
        ("How can overfitting be reduced?", "Use train-test splitting, cross-validation, regularization, simpler models, and careful feature selection."),
        ("What is data leakage?", "It occurs when training uses future or unavailable information, causing unrealistically high performance."),
        ("What are R2, RMSE, and MAE?", "They are regression metrics. R2 measures explained variation, RMSE measures squared-error impact, and MAE measures average absolute error."),
        ("Why might MAPE be unreliable here?", "MAPE can become extremely large when actual yield values are close to zero."),
        ("How does the app help farmers or users?", "It converts soil and weather inputs into crop suggestions, yield estimates, explanations, and improvement actions."),
        ("What are limitations of this system?", "Predictions depend on training data quality, region coverage, current weather, market factors, and real field conditions."),
        ("How would you improve this project?", "Add real-time weather, larger regional datasets, soil test integration, validation with field data, and model monitoring."),
        ("How is prediction history useful?", "It helps track previous inputs and outputs for comparison, analytics, and user records."),
    ]
    for i, (q, a) in enumerate(qa, 1):
        pdf.para(f"Q{i}. {q}", size=9, font="B", gap=1)
        pdf.para(f"Answer: {a}", size=9, indent=12, gap=5)

    pdf.heading("9. Short Presentation Script")
    pdf.para(
        "This project is an AI based crop advisory dashboard. The user enters soil nutrients, moisture, "
        "temperature, humidity, soil type, and state. The system engineers additional features and predicts "
        "an agro-zone using KMeans clustering. Then classification models recommend the best crop, while a "
        "LightGBM regression model predicts expected yield. SHAP values explain why the prediction was made, "
        "and counterfactual analysis suggests how changing controllable inputs could improve yield. Finally, "
        "the Streamlit dashboard displays charts, recommendations, reports, and optional prediction history."
    )

    pdf.heading("10. Viva Tips")
    for item in [
        "Explain classification and regression clearly with this project's examples.",
        "Mention that preprocessing and feature order must match training.",
        "Use SHAP as the answer for explainability and transparency.",
        "Use counterfactual analysis as the answer for what-if improvement suggestions.",
        "Be honest that model output is decision support, not a guaranteed agricultural result.",
    ]:
        pdf.bullet(item)

    pdf.write()


if __name__ == "__main__":
    build_pdf()
    print(OUT.resolve())
