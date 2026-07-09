"""
data_loader.py
Utilitas untuk mengakses dan menghitung data citra proyek BDC Klasifikasi Sampah.

Dipakai oleh notebook-notebook di `notebooks/` (EDA, preprocessing, training, prediksi)
agar logic path handling & pembacaan data tidak ditulis ulang di tiap notebook.
"""

from pathlib import Path
import random
import hashlib

import pandas as pd
from PIL import Image

# ---------------------------------------------------------------------------
# Konstanta proyek
# ---------------------------------------------------------------------------
CLASS_NAMES = ["recycle", "electronic", "organic"]
CLASS_LABEL_MAP = {"recycle": 0, "electronic": 1, "organic": 2}
LABEL_CLASS_MAP = {v: k for k, v in CLASS_LABEL_MAP.items()}

VALID_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------------------
# Path handling
# ---------------------------------------------------------------------------
def get_project_root(marker: str = "requirements.txt") -> Path:
    """
    Mencari root folder proyek secara otomatis dengan menelusuri parent directory
    hingga menemukan file penanda (default: requirements.txt).
    Memudahkan notebook dipanggil dari lokasi mana pun tanpa hardcode '../'.
    """
    current = Path.cwd()
    for parent in [current, *current.parents]:
        if (parent / marker).exists():
            return parent
    raise FileNotFoundError(
        f"Tidak dapat menemukan root proyek (penanda '{marker}' tidak ditemukan) "
        f"mulai dari {current}"
    )


def get_data_dir(split: str = "train", stage: str = "raw", root: Path | None = None) -> Path:
    """
    Mengembalikan path folder data sesuai struktur proyek: data/<stage>/<split>

    Contoh:
        get_data_dir("train", "raw")        -> data/raw/train
        get_data_dir("val", "processed")    -> data/processed/val
    """
    root = root or get_project_root()
    data_dir = root / "data" / stage / split
    return data_dir


# ---------------------------------------------------------------------------
# Pembacaan & penghitungan citra
# ---------------------------------------------------------------------------
def list_image_paths(class_dir: Path) -> list[Path]:
    """Mengembalikan list path seluruh file citra valid di sebuah folder kelas."""
    if not class_dir.exists():
        return []
    return sorted(
        f for f in class_dir.iterdir()
        if f.is_file() and f.suffix.lower() in VALID_EXT
    )


def count_images_per_class(base_dir: Path, class_names: list[str] = CLASS_NAMES) -> pd.DataFrame:
    """
    Menghitung jumlah citra valid di setiap subfolder kelas pada base_dir.
    Mengembalikan DataFrame dengan kolom: kelas, label, jumlah_citra, persentase.
    """
    records = []
    for cls in class_names:
        cls_dir = base_dir / cls
        if not cls_dir.exists():
            print(f"[PERINGATAN] Folder kelas tidak ditemukan: {cls_dir}")
        n_images = len(list_image_paths(cls_dir))
        records.append({
            "kelas": cls,
            "label": CLASS_LABEL_MAP.get(cls),
            "jumlah_citra": n_images,
        })

    df = pd.DataFrame(records)
    total = df["jumlah_citra"].sum()
    df["persentase"] = (df["jumlah_citra"] / total * 100).round(2) if total > 0 else 0
    return df.sort_values("jumlah_citra", ascending=False).reset_index(drop=True)


def build_filepath_label_df(base_dir: Path, class_names: list[str] = CLASS_NAMES) -> pd.DataFrame:
    """
    Membangun DataFrame berisi seluruh path citra beserta label kelasnya.
    Berguna sebagai input ke data generator/tf.data pada tahap training,
    atau untuk sampling citra saat EDA.

    Kolom: filepath, kelas, label
    """
    rows = []
    for cls in class_names:
        cls_dir = base_dir / cls
        for fp in list_image_paths(cls_dir):
            rows.append({"filepath": str(fp), "kelas": cls, "label": CLASS_LABEL_MAP.get(cls)})
    return pd.DataFrame(rows)


def imbalance_ratio(df_counts: pd.DataFrame, count_col: str = "jumlah_citra") -> float:
    """Menghitung rasio jumlah citra kelas terbanyak terhadap kelas tersedikit."""
    max_count = df_counts[count_col].max()
    min_count = df_counts[count_col].min()
    if min_count == 0:
        return float("inf")
    return round(max_count / min_count, 2)


def sample_image_paths(
    base_dir: Path,
    class_names: list[str] = CLASS_NAMES,
    n_samples: int = 5,
    seed: int = 42,
) -> dict[str, list[Path]]:
    """
    Mengambil sampel path citra secara acak untuk tiap kelas.
    Berguna untuk inspeksi visual (variasi sudut, pencahayaan, latar belakang) saat EDA.

    Mengembalikan dict: {nama_kelas: [path1, path2, ...]}
    """
    rng = random.Random(seed)
    samples = {}
    for cls in class_names:
        cls_dir = base_dir / cls
        paths = list_image_paths(cls_dir)
        if not paths:
            samples[cls] = []
            continue
        k = min(n_samples, len(paths))
        samples[cls] = rng.sample(paths, k)
    return samples


def get_image_metadata(
    base_dir: Path,
    class_names: list[str] = CLASS_NAMES,
    n_sample_per_class: int | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Membaca metadata (ukuran/resolusi & format) seluruh citra tanpa men-decode isi pikselnya
    (Image.open bersifat lazy, hanya membaca header) — sehingga tetap cepat walau dataset besar.

    Jika n_sample_per_class diisi, hanya sejumlah itu citra per kelas yang diperiksa
    (mempercepat proses untuk dataset sangat besar). None berarti periksa seluruh citra.

    Mengembalikan DataFrame dengan kolom:
    filepath, kelas, width, height, aspect_ratio, format, mode
    """
    rng = random.Random(seed)
    records = []
    for cls in class_names:
        cls_dir = base_dir / cls
        paths = list_image_paths(cls_dir)
        if n_sample_per_class is not None and len(paths) > n_sample_per_class:
            paths = rng.sample(paths, n_sample_per_class)

        for fp in paths:
            try:
                with Image.open(fp) as img:
                    w, h = img.size
                    records.append({
                        "filepath": str(fp),
                        "kelas": cls,
                        "width": w,
                        "height": h,
                        "aspect_ratio": round(w / h, 3) if h else None,
                        "format": img.format,
                        "mode": img.mode,
                    })
            except Exception as e:
                print(f"[PERINGATAN] Gagal membaca {fp}: {e}")

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Pemeriksaan kualitas data
# ---------------------------------------------------------------------------
def _compute_file_hash(filepath: Path, chunk_size: int = 8192) -> str:
    """Menghitung hash MD5 dari isi file, dipakai untuk mendeteksi citra duplikat persis."""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def check_data_quality(base_dir: Path, class_names: list[str] = CLASS_NAMES) -> dict:
    """
    Memeriksa kualitas data dalam satu kali pemindaian per file:
    - file berukuran 0 byte
    - citra corrupt/rusak (gagal dibuka & diverifikasi oleh PIL)
    - citra duplikat persis (berdasarkan hash MD5 isi file)

    File 0 byte tidak diperiksa lebih lanjut (corrupt/hash), begitu juga file corrupt
    tidak dihitung hash-nya, agar proses tidak sia-sia pada file yang sudah jelas rusak.

    Mengembalikan dict berisi 3 DataFrame: 'zero_byte', 'corrupt', 'duplicates'.
    """
    zero_byte_records = []
    corrupt_records = []
    hash_map: dict[str, list[dict]] = {}

    for cls in class_names:
        cls_dir = base_dir / cls
        for fp in list_image_paths(cls_dir):
            size = fp.stat().st_size
            if size == 0:
                zero_byte_records.append({"filepath": str(fp), "kelas": cls, "size_bytes": size})
                continue

            is_corrupt = False
            try:
                with Image.open(fp) as img:
                    img.verify()
            except Exception as e:
                is_corrupt = True
                corrupt_records.append({"filepath": str(fp), "kelas": cls, "error": str(e)})

            if is_corrupt:
                continue

            try:
                file_hash = _compute_file_hash(fp)
                hash_map.setdefault(file_hash, []).append({"filepath": str(fp), "kelas": cls})
            except Exception as e:
                print(f"[PERINGATAN] Gagal menghitung hash {fp}: {e}")

    zero_byte_df = pd.DataFrame(zero_byte_records, columns=["filepath", "kelas", "size_bytes"])
    corrupt_df = pd.DataFrame(corrupt_records, columns=["filepath", "kelas", "error"])

    duplicate_records = []
    for file_hash, entries in hash_map.items():
        if len(entries) > 1:
            for entry in entries:
                duplicate_records.append({**entry, "hash": file_hash, "jumlah_duplikat": len(entries)})
    duplicate_df = pd.DataFrame(duplicate_records, columns=["filepath", "kelas", "hash", "jumlah_duplikat"])

    return {"zero_byte": zero_byte_df, "corrupt": corrupt_df, "duplicates": duplicate_df}


def export_quality_report(quality_dict: dict, output_path: Path) -> pd.DataFrame:
    """
    Menggabungkan hasil check_data_quality() menjadi satu daftar (filepath, kelas, issue_type)
    dan menyimpannya sebagai CSV — dipakai sebagai acuan pembersihan data pada tahap preprocessing.
    """
    frames = []
    for issue_type, df in quality_dict.items():
        if df.empty:
            continue
        tmp = df[["filepath", "kelas"]].copy()
        tmp["issue_type"] = issue_type
        frames.append(tmp)

    combined = (
        pd.concat(frames, ignore_index=True) if frames
        else pd.DataFrame(columns=["filepath", "kelas", "issue_type"])
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)
    return combined