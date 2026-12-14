# Prediksi Churn Pelanggan Telekomunikasi

Aplikasi web untuk memprediksi apakah pelanggan telekomunikasi berisiko berhenti berlangganan (churn).
Tugas Besar Machine Learning - Dhea Faramita (202343501496).

## Teknologi
- Model: neural network **PyTorch** (`model/churn_model.pth`), dilatih di Google Colab
- Backend dan UI: **Flask** (HTML + CSS)
- Dataset: Kaggle - Telco Customer Churn (BlastChar / IBM)

## Struktur proyek
```
churn-app/
  app.py               # aplikasi Flask (route dan form)
  churn_model.py       # arsitektur model, memuat .pth, prediksi
  templates/index.html # tampilan (User Interface)
  model/churn_model.pth# model hasil training di Google Colab
  requirements.txt
```

## Cara menjalankan
```
pip install -r requirements.txt
python app.py
```
Setelah menjalankan python app.py, buka http://127.0.0.1:5000 di browser pada komputer yang sama (alamat ini hanya bisa dibuka di komputer yang menjalankan aplikasi), isi data pelanggan, lalu klik **Prediksi Churn**.

## Cara kerja
1. Pengguna mengisi data pelanggan di form web.
2. Data diubah menjadi fitur (standarisasi untuk angka, one-hot untuk kategori) memakai parameter yang tersimpan di dalam file `.pth`.
3. Model PyTorch menghitung probabilitas churn.
4. Aplikasi menampilkan probabilitas, status risiko, dan rekomendasi tindakan.
