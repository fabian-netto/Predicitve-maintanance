from flask import Flask, request, render_template
import numpy as np
import joblib

app = Flask(__name__)

# Load models
clf = joblib.load("classification_model.pkl")
reg = joblib.load("regression_model.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    failure_pred = None
    maintenance_cost_pred = None
    maintenance_submitted = False
    error = None

    try:
        if len(request.form) > 0:
            # -------------------------
            # SENSOR FEATURES
            # -------------------------
            sensor_features = [
                float(request.form.get("air_temperature", 0)),
                float(request.form.get("process_temperature", 0)),
                float(request.form.get("rotational_speed", 0)),
                float(request.form.get("torque", 0)),
                float(request.form.get("tool_wear", 0)),
                float(request.form.get("voltage", 0)),
                float(request.form.get("current", 0)),
                float(request.form.get("vibration_level", 0)),
                float(request.form.get("pressure", 0))
            ]

            # -------------------------
            # CATEGORICAL FEATURES (Dummies)
            # -------------------------
            categorical_features = [
                int(request.form.get("location_Plant_B", 0)),
                int(request.form.get("location_Plant_C", 0)),
                int(request.form.get("location_Plant_D", 0)),
                int(request.form.get("machine_type_Type_B", 0)),
                int(request.form.get("machine_type_Type_C", 0)),
                int(request.form.get("shift_Morning", 0)),
                int(request.form.get("shift_Night", 0)),
                int(request.form.get("maintenance_level_Low", 0)),
                int(request.form.get("maintenance_level_Medium", 0))
            ]

            # -------------------------
            # CLASSIFICATION
            # -------------------------
            clf_input = np.array([sensor_features + categorical_features])
            failure_pred = int(clf.predict(clf_input)[0])

            # -------------------------
            # REGRESSION (ONLY IF FAILURE)
            # -------------------------
            if failure_pred == 1:
                # Check if all maintenance factors are filled
                factors = ["parts_replacement_cost", "labor_hours", "downtime_hours", "failure_severity_score"]
                if all(request.form.get(f) not in [None, ""] for f in factors):
                    maintenance_submitted = True
                    maintenance_factors = [
                        float(request.form.get("parts_replacement_cost", 0)),
                        float(request.form.get("labor_hours", 0)),
                        float(request.form.get("downtime_hours", 0)),
                        float(request.form.get("failure_severity_score", 0))
                    ]

                    # -------------------------
                    # Regression input: exact same order as training
                    # -------------------------
                    reg_input = np.array([sensor_features + [failure_pred] + maintenance_factors + categorical_features])
                    maintenance_cost_pred = round(float(reg.predict(reg_input)[0]), 2)

    except Exception as e:
        error = str(e)

    return render_template(
        "index.html",
        failure_prediction=failure_pred,
        maintenance_cost_prediction=maintenance_cost_pred,
        maintenance_submitted=maintenance_submitted,
        error=error
    )

if __name__ == "__main__":
    app.run(debug=True)