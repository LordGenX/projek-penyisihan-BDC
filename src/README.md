# src/

Kode Python modular yang dipanggil dari notebook, supaya notebook tetap ringkas dan logic bisa dipakai ulang.

- `data_loader.py` — fungsi load dataset & path handling
- `preprocessing.py` — resize, normalisasi
- `augmentation.py` — augmentasi data (rotasi, flip, zoom, brightness)
- `model.py` — definisi arsitektur (baseline CNN & transfer learning)
- `train.py` — loop/fungsi training & callback (EarlyStopping, ModelCheckpoint)
- `evaluate.py` — perhitungan Macro F1, confusion matrix
- `predict.py` — fungsi prediksi & pembuatan file submission
