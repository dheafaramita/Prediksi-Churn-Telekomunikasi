"""Aplikasi web prediksi churn pelanggan telekomunikasi (Flask + model PyTorch)."""
from flask import Flask, render_template, request
from churn_model import load_model, predict_proba

app = Flask(__name__)
model, meta, THRESHOLD, METRICS = load_model()
CATS = dict(zip(meta["cat_cols"], meta["categories"]))

# Definisi form: (nama kolom, label, tipe, nilai awal)
SECTIONS = [
    ("Data Pelanggan", [
        ("gender", "Jenis kelamin", "select", "Female"),
        ("SeniorCitizen", "Lansia (65+)", "senior", "0"),
        ("Partner", "Punya pasangan", "select", "No"),
        ("Dependents", "Punya tanggungan", "select", "No"),
    ]),
    ("Layanan yang Digunakan", [
        ("PhoneService", "Layanan telepon", "select", "Yes"),
        ("MultipleLines", "Banyak saluran telepon", "select", "No"),
        ("InternetService", "Layanan internet", "select", "Fiber optic"),
        ("OnlineSecurity", "Keamanan online", "select", "No"),
        ("OnlineBackup", "Backup online", "select", "No"),
        ("DeviceProtection", "Proteksi perangkat", "select", "No"),
        ("TechSupport", "Dukungan teknis", "select", "No"),
        ("StreamingTV", "Streaming TV", "select", "No"),
        ("StreamingMovies", "Streaming film", "select", "No"),
    ]),
    ("Kontrak dan Tagihan", [
        ("Contract", "Jenis kontrak", "select", "Month-to-month"),
        ("PaperlessBilling", "Tagihan tanpa kertas", "select", "Yes"),
        ("PaymentMethod", "Metode pembayaran", "select", "Electronic check"),
        ("tenure", "Lama berlangganan (bulan)", "number", "5"),
        ("MonthlyCharges", "Tagihan bulanan", "number", "75.5"),
        ("TotalCharges", "Total tagihan", "number", "400"),
    ]),
]
DEFAULTS = {name: default for _, fields in SECTIONS for name, _, _, default in fields}


def build_fields():
    out = []
    for title, fields in SECTIONS:
        items = []
        for name, label, kind, default in fields:
            options = None
            if kind == "select":
                options = CATS.get(name, [])
            items.append({"name": name, "label": label, "kind": kind, "options": options})
        out.append({"title": title, "fields": items})
    return out


def advice(prob):
    if prob >= 0.75:
        return "Risiko sangat tinggi. Segera hubungi pelanggan dan tawarkan promo retensi atau kontrak jangka panjang."
    if prob >= THRESHOLD:
        return "Pelanggan berisiko berhenti. Pertimbangkan promo retensi atau paket yang lebih sesuai."
    if prob >= 0.35:
        return "Risiko sedang. Pantau pelanggan dan jaga kualitas layanan."
    return "Risiko rendah. Pelanggan kemungkinan besar tetap berlangganan."


@app.route("/", methods=["GET", "POST"])
def index():
    values, result, error = dict(DEFAULTS), None, None
    if request.method == "POST":
        values = {k: request.form.get(k, v) for k, v in DEFAULTS.items()}
        try:
            for col in meta["num_cols"]:
                float(values[col])
            prob = predict_proba(model, meta, values)
            result = {"prob": round(prob * 100, 1), "churn": prob >= THRESHOLD, "advice": advice(prob)}
        except (ValueError, KeyError):
            error = "Pastikan kolom angka (lama berlangganan, tagihan) diisi dengan benar."
    return render_template("index.html", sections=build_fields(), values=values,
                           result=result, error=error, metrics=METRICS)


if __name__ == "__main__":
    app.run(debug=True)
