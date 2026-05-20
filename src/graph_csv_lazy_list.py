from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Optional, Callable
import pandas as pd
import torch
import gc

try:
    from torch_geometric.data import Data as PyGData
except Exception:
    PyGData = object


class LazyGraphList:
    """
    Oggetto list-like e RAM-light per dataset di grafi costruiti da CSV.
    Ogni accesso legge un solo file, costruisce il grafo PyG e libera la RAM.

    Parametri
    ----------
    files : list[Path]
        Elenco di file CSV/TSV, uno per campione.
    labels : dict[str, int]
        Mappa {case_id: label intera}.
    create_graph_fn : Callable[[pd.DataFrame], PyGData]
        Funzione che costruisce il grafo, tipicamente utils.create_Graph_from_Panda.
    sep : str | None
        Separatore; se None viene dedotto (.tsv -> tab, altrimenti ',').
    """

    def __init__(
        self,
        files: List[Path],
        labels: Dict[str, int],
        create_graph_fn: Callable[[pd.DataFrame], "PyGData"],
        sep: Optional[str] = None
    ):
        self.files = files
        self.labels = labels
        self.create_graph_fn = create_graph_fn
        self.sep = sep

    def __len__(self) -> int:
        return len(self.files)

    def _case_id_from_filename(self, p: Path) -> str:
        return p.stem.split('_')[0]

    def _read_one_csv(self, p: Path) -> pd.DataFrame:
        '''
        suf = p.suffix.lower()
        if self.sep is None:
            sep = "\t" if suf in (".tsv", ".txt") else ","
        else:
            sep = self.sep
        wanted_cols = ["tf", "gene", "force"]
        dtypes = {
            "tf": "category",
            "gene": "category",
            #"force": "float32",
            # intentionally NOT loading 'motif'
        }

        df = pd.read_csv(p, sep=sep,usecols=wanted_cols,dtype=dtypes,low_memory=False)

        if 'force' in df.columns:
            df['force'] = pd.to_numeric(df['force'], errors='coerce').astype('float32')
        if "force" in df.columns:
            # cast provvisorio a string per fare pulizia
            force_str = df["force"].astype(str).str.strip()

            # caso "- .1234" -> "-0.1234"
            force_str = force_str.str.replace(r"^-\s*\.(\d+)$",r"-0.\1",regex=True,)
            # caso "-.1234" -> "-0.1234"
            force_str = force_str.str.replace(r"^-\.(\d+)$",r"-0.\1",regex=True,)
            # caso ".1234" -> "0.1234"
            force_str = force_str.str.replace(r"^\.(\d+)$",r"0.\1",regex=True,)
            # eventuali stringhe tipo "-" sole -> diventano NaN
            force_str = force_str.replace("-", None)

            # ora convertiamo in numerico
            df["force"] = pd.to_numeric(force_str, errors="coerce").astype("float32")
            '''
        df = pd.read_parquet(p)
        return df

    def __getitem__(self, idx: int):
        p: Path = self.files[idx]
        case_id = self._case_id_from_filename(p)

        df = self._read_one_csv(p)
        #data = self.create_graph_fn(df) #work without gene expression
        data = self.create_graph_fn(df, case_id)


        if case_id in self.labels:
            data.y = torch.tensor([self.labels[case_id]], dtype=torch.long)
        data.case_id = case_id

        # libera subito il DataFrame
        del df
        gc.collect()
        return data
