import re
import os
from pathlib import Path
import pandas as pd
from tqdm import tqdm

def clean_force_series(force_series: pd.Series) -> pd.Series:
    """
    Pulisce la colonna 'force':
    - risolve "- .1553" -> "-0.1553"
    - risolve "-.1553"  -> "-0.1553"
    - risolve ".1553"   -> "0.1553"
    - sostituisce "-" isolato con NaN
    - converte tutto in float32
    - rimpiazza NaN con 0.0
    """
    
    s = force_series.astype(str).str.strip()

    # "- .1234" -> "-0.1234"
    s = s.str.replace(r"^-\s*\.(\d+)$", r"-0.\1", regex=True)

    # "-.1234" -> "-0.1234"
    s = s.str.replace(r"^-\.(\d+)$", r"-0.\1", regex=True)

    # ".1234" -> "0.1234"
    s = s.str.replace(r"^\.(\d+)$", r"0.\1", regex=True)

    # "-" -> NaN
    s = s.replace("-", None)

    # to float32 with NaN for anything weird
    out = pd.to_numeric(s, errors="coerce").astype("float32")

    # fill NaN with 0.0 (so model doesn't get NaN in edge_attr)
    out = out.fillna(0.0).astype("float32")
   
    #force = force.astype("float32", copy=False)
 
    return out


def read_and_clean_single_csv(csv_path: Path, columns=("tf","gene","force")) -> pd.DataFrame:
    """
    Legge un singolo CSV grezzo, estrae solo le colonne necessarie,
    pulisce i tipi e restituisce un DataFrame pulito pronto per parquet.
    """
    suf = csv_path.suffix.lower()
    if suf in (".tsv", ".txt"):
        sep = "\t"
    else:
        sep = ","

    # 1. leggi solo le colonne che ti servono
    df = pd.read_csv(
        csv_path,
        sep=sep,
        usecols=list(columns),
        low_memory=False,  # evita l'inferenza chunkata
        dtype={
            # tf/gene le leggiamo come string per poi castare a category
            "tf": "string",
            "gene": "string",
            # force la leggiamo come string temporanea, NON come float qui
            # perché potrebbe avere "- .123" ecc.
            # quindi NON forziamo dtype su "force" in read_csv
        }
    )

    # 2. pulisci "force" e mettila come float32 clean
    if "force" in df.columns:
        df["force"] = clean_force_series(df["force"])
    else:
        # se manca, crea colonna costante 0.0
        df["force"] = 0.0
        df["force"] = df["force"].astype("float32")

    # 3. comprimi tf/gene come category, risparmiando memoria e spazio su disco parquet
    #    (Parquet salva le category come dictionary encoding)
    df["tf"] = df["tf"].astype("category")
    df["gene"] = df["gene"].astype("category")

    # force è già float32
    df["force"] = df["force"].astype("float32")

    return df[["tf","gene","force"]]


def preprocess_all_to_parquet(
    src_dir: str,
    dst_dir: str,
    pattern: str = "*_panda.*",
    compression: str = "zstd"
):
    """
    Scansiona tutti i file raw in src_dir, li pulisce e li salva in formato parquet compresso in dst_dir.

    src_dir   : directory con i CSV grezzi enormi
    dst_dir   : directory dove salvare i parquet puliti
    pattern   : pattern dei file da considerare (es: "*_panda.csv")
    compression : 'zstd' è ottima (piccola e veloce), puoi usare anche 'snappy'
    """
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    files = sorted([p for p in src_dir.glob(pattern) if p.is_file()])

    print(f"Trovati {len(files)} file da preprocessare.")

    for p in tqdm(files, desc="Preprocessing to parquet"):
        # Leggi & pulisci
        df_clean = read_and_clean_single_csv(p, columns=("tf","gene","force"))

        # Nome sample = stem del file originale (senza estensione)
        case_id = p.stem

        # Path di output parquet
        out_path = dst_dir / f"{case_id}.parquet"

        # Scrivi parquet con compressione
        df_clean.to_parquet(
            out_path,
            index=False,
            compression=compression
        )

if __name__ == "__main__":
    preprocess_all_to_parquet(
        src_dir="../data/processed/panda_per_sample_Normal/",
        dst_dir="../data/processed/parquet_per_sample/",
        pattern="*_panda.csv",  # adatta al tuo naming
        compression="zstd"      # 'zstd' ottimo in genere su HPC
    )
