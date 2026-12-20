from pathlib import Path
import pandas as pd
import joblib
from constants import TRADINGVIEW_CSV, TRADINGVIEW_DF_MES, TRADINGVIEW_DF_MNQ


def entry():
    dossier = Path(TRADINGVIEW_CSV)
    print(f"Reading files from {TRADINGVIEW_CSV}")

    for ticker, a_motif in zip(("MES1!","MNQ1!"), (["CME_MINI_MES1!, 1*.csv","CME_MINI_MNQ1!, 1*.csv"])):
        fichiers = sorted(dossier.glob(a_motif))
        if not fichiers:
            raise FileNotFoundError(f"Aucun fichier trouvé avec le motif '{a_motif}' dans {dossier.resolve()}")

        dfs = []
        colonnes_source = ["time", "open", "high", "low", "close", "volume"]
        renommage = {
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
        colonnes_finales = ["Open", "High", "Low", "Close", "Volume"]

        for fichier in fichiers:
            df = pd.read_csv(fichier)
            df.columns = [c.strip().lower() for c in df.columns]

            # Vérifie les colonnes obligatoires (hors volume au cas où un export ne l'aurait pas)
            obligatoires = ["time", "open", "high", "low", "close"]
            manquantes = [c for c in obligatoires if c not in df.columns]
            if manquantes:
                raise ValueError(f"Colonnes manquantes dans {fichier.name} : {manquantes}")

            if "volume" not in df.columns:
                df["volume"] = 0

            df = df[colonnes_source].copy()
            df["time"] = pd.to_datetime(df["time"], utc=False)
            df = df.set_index("time")

            # Renomme en majuscules pour chaque DataFrame individuel aussi
            df = df.rename(columns=renommage)[colonnes_finales]
            dfs.append(df)

        print(f"{len(dfs)} fichiers chargés.")

        # Fusion en un seul DataFrame trié chronologiquement et dédupliqué sur l'index 'time'
        df_fusionne = pd.concat(dfs, axis=0).sort_index()
        df_fusionne = df_fusionne[~df_fusionne.index.duplicated(keep="last")][colonnes_finales]

        print(df_fusionne.info())
        print(df_fusionne.head())
        print(df_fusionne.tail())
        print(len(df_fusionne))
        output_filename = None
        if "MES" in ticker:
            output_filename = TRADINGVIEW_DF_MES
        elif "MNQ" in ticker:
            output_filename = TRADINGVIEW_DF_MNQ
        assert output_filename is not None
        joblib.dump(df_fusionne, output_filename, compress=3)
        print(f"Writing DF to {output_filename}")


if __name__ == "__main__":
    entry()