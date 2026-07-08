"""
data_loader.py
Utilitas untuk mengakses dan menghitung data citra proyek BDC Klasifikasi Sampah.

Dipakai oleh notebook-notebook di `notebooks/` (EDA, preprocessing, training, prediksi)
agar logic path handling & pembacaan data tidak ditulis ulang di tiap notebook.
"""

from pathlib import Path
import random
import pandas as pd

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