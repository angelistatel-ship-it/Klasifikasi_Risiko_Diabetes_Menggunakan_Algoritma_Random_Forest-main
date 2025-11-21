from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')  # Hindari error GUI Matplotlib di Flask
import matplotlib.pyplot as plt
import os
import json
import plotly
import plotly.graph_objs as go
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, accuracy_score

app = Flask(__name__)

# Gunakan model Random Forest
model = joblib.load('model_random_forest.pkl')

# Baca dataset
DATA_PATH = 'diabetes.csv'
df = pd.read_csv(DATA_PATH)

# Pastikan folder static ada
if not os.path.exists('static'):
    os.makedirs('static')


# =========================
# HALAMAN UTAMA
# =========================
@app.route('/')
def home():
    dataset_options = df.index.tolist()
    return render_template('index.html', dataset_options=dataset_options)


# =========================
# AMBIL 1 BARIS DATASET BERDASARKAN INDEX
# =========================
@app.route('/get_dataset/<int:row_id>', methods=['GET'])
def get_dataset(row_id):
    try:
        if row_id < 0 or row_id >= len(df):
            return jsonify({'error': 'Indeks di luar jangkauan dataset'})
        row = df.iloc[row_id].to_dict()
        return jsonify(row)
    except Exception as e:
        return jsonify({'error': str(e)})


# =========================
# PROSES PREDIKSI
# =========================
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Ambil data input dari form HTML
        input_data = [
            float(request.form['kehamilan']),
            float(request.form['glukosa']),
            float(request.form['tekanan_darah']),
            float(request.form['ketebalan_kulit']),
            float(request.form['insulin']),
            float(request.form['BMI']),
            float(request.form['fungsi_silsilah_diabetes']),
            float(request.form['usia'])
        ]

        columns = ['kehamilan', 'glukosa', 'tekanan_darah', 'ketebalan_kulit',
                   'insulin', 'BMI', 'fungsi_silsilah_diabetes', 'usia']
        final_input = pd.DataFrame([input_data], columns=columns)

        # Prediksi dengan model Random Forest
        prediction = model.predict(final_input)[0]
        probability = model.predict_proba(final_input)[0][1] * 100

        # Hasil teks
        if prediction == 1:
            result_text = "Pasien Berisiko Diabetes (Positif)"
            color = "danger"
        else:
            result_text = "Pasien Tidak Berisiko Diabetes (Negatif)"
            color = "success"

        # =========================
        # Bar Chart
        # =========================
        plt.figure(figsize=(4, 3))
        plt.bar(['Tidak Berisiko', 'Berisiko'], [100 - probability, probability], color=['green', 'red'])
        plt.title('Risiko Diabetes (%)')
        plt.ylabel('Probabilitas (%)')
        plt.tight_layout()
        plt.savefig('static/bar_chart.png')
        plt.close()

        # =========================
        # Gauge Chart (Plotly)
        # =========================
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability,
            title={'text': "Risiko Diabetes (%)"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "red" if prediction == 1 else "green"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgreen"},
                    {'range': [50, 75], 'color': "yellow"},
                    {'range': [75, 100], 'color': "red"}
                ]
            }
        ))
        gauge_json = json.dumps(gauge, cls=plotly.utils.PlotlyJSONEncoder)

        # =========================
        # Pie Chart (Plotly)
        # =========================
        pie = go.Figure(data=[go.Pie(
            labels=['Tidak Berisiko', 'Berisiko'],
            values=[100 - probability, probability],
            marker=dict(colors=['green', 'red']),
            hole=0.3
        )])
        pie.update_layout(title='Proporsi Risiko Diabetes (%)')
        pie_json = json.dumps(pie, cls=plotly.utils.PlotlyJSONEncoder)

        # =========================
        # Feature Importance
        # =========================
        importances = model.feature_importances_
        feature_importance_df = pd.DataFrame({
            'Fitur': columns,
            'Pentingnya': importances
        }).sort_values(by='Pentingnya', ascending=False)

        plt.figure(figsize=(8, 5))
        sns.barplot(x='Pentingnya', y='Fitur', data=feature_importance_df, palette='viridis')
        plt.title('Peringkat Pentingnya Fitur - Random Forest')
        plt.tight_layout()
        plt.savefig('static/feature_importance.png')
        plt.close()

        return render_template(
            'index.html',
            prediction_text=result_text,
            probability_text=f"Probabilitas: {probability:.2f}%",
            color=color,
            bar_chart_file='bar_chart.png',
            gauge_json=gauge_json,
            pie_json=pie_json,
            tree_plot_file='feature_importance.png',
            dataset_options=df.index.tolist()
        )

    except Exception as e:
        return render_template(
            'index.html',
            prediction_text=f"Terjadi kesalahan: {str(e)}",
            color="warning",
            dataset_options=df.index.tolist()
        )


# =========================
# HALAMAN EVALUASI MODEL
# =========================
@app.route('/evaluation')
def evaluation():
    try:
        # Kolom target
        if 'hasil' not in df.columns:
            return "Kolom target 'hasil' tidak ditemukan di dataset."

        # Pisahkan fitur dan target
        X = df.drop(columns=['hasil'])
        y_true = df['hasil']

        # Prediksi dengan model
        y_pred = model.predict(X)
        y_proba = model.predict_proba(X)[:, 1]

        # Classification Report
        class_report = classification_report(y_true, y_pred, output_dict=True)
        report_df = pd.DataFrame(class_report).transpose()

        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(4, 3))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.xlabel('Prediksi')
        plt.ylabel('Aktual')
        plt.tight_layout()
        plt.savefig('static/confusion_matrix.png')
        plt.close()

        # ROC Curve dan AUC
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)

        plt.figure(figsize=(4, 3))
        plt.plot(fpr, tpr, color='blue', lw=2, label=f'AUC = {roc_auc:.2f}')
        plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.tight_layout()
        plt.savefig('static/roc_curve.png')
        plt.close()

        # Akurasi
        accuracy = accuracy_score(y_true, y_pred) * 100

        return render_template(
            'evaluation.html',
            accuracy=f"{accuracy:.2f}%",
            roc_auc=f"{roc_auc:.2f}",
            cm_file='confusion_matrix.png',
            roc_file='roc_curve.png',
            tables=[report_df.to_html(classes='table table-bordered table-striped text-center', header=True)]
        )

    except Exception as e:
        return f"Terjadi kesalahan saat evaluasi model: {str(e)}"

if __name__ == "__main__":
    app.run(debug=True)