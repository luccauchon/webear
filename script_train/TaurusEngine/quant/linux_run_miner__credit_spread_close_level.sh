#!/usr/bin/env bash

# --- Configuration des variables globales ---
set -uo pipefail
export LC_ALL=C LANG=C  # Force le point décimal (0.999 et non 0,999)

# Sécurité : si lancé via "sh script.sh", on repasse sous bash (tableaux, [[ ]], etc.)
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi

dossierInitial="$PWD"
scriptPath="../../../src/optimizers/quantloop"
scriptPython1="./quant_morning_alpha_miner.py"
scriptPython2="./quant_morning_beta_miner_realtime_and_backtesting.py"

# --- Interpréteur Python (spécifique Rocky/RHEL) ---
# Rocky 8 : pas de "python3" par défaut ; Rocky 9 : python3 = 3.9.
# On privilégie l'environnement actif (conda/venv), puis 3.12/3.11, puis python3.
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  PYTHON="$CONDA_PREFIX/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
  PYTHON="$VIRTUAL_ENV/bin/python"
elif command -v python3.12 >/dev/null 2>&1; then
  PYTHON=python3.12
elif command -v python3.11 >/dev/null 2>&1; then
  PYTHON=python3.11
elif command -v python3 >/dev/null 2>&1; then
  PYTHON=python3
else
  echo "ERREUR : aucun Python trouvé. Ex. : sudo dnf install -y python3.11" >&2
  exit 1
fi

echo "Python utilisé : $("$PYTHON" -c 'import sys; print(sys.executable, sys.version.split()[0])')"

# --- Paramètres fixes ---
workers=128
featureDim=11
et1="15:59"
outputDir="quant/miner1__credit_spread_close_level"

# Variables d'environnement
export Q__DISPLAY_RATE=1000

# 128 workers : remonte la limite soft de fichiers ouverts si permis
# (Rocky : soft=1024 par défaut -> "Too many open files" en multiprocessing)
ulimit -n 65535 2>/dev/null || true

# --- Listes des valeurs variables ---
listeSt2=(
  "10:00" "10:15" "10:30" "10:45"
  "11:00" "11:15" "11:30" "11:45"
  "12:00" "12:15" "12:30" "12:45"
  "13:00" "13:15" "13:30" "13:45"
  "14:00" "14:15" "14:30" "14:45"
  "15:00" "15:15" "15:30" "15:45"
)
listeSeuil=("0.9995" "1.0005")
listeEtGtOpen=(0 1)

# Listes pour accumuler les arguments du second script
argsEt1=()
argsEt2=()
argsSt1=()
argsSt2=()
argsSeuil=()

# --- Exécution ---
cd "$scriptPath" || { echo "ERREUR : dossier introuvable : $scriptPath" >&2; exit 1; }
trap 'cd "$dossierInitial"' EXIT  # Retour au dossier d'origine, même en cas d'erreur

[[ -f "$scriptPython1" ]] || { echo "ERREUR : $scriptPython1 introuvable dans $PWD" >&2; exit 1; }
[[ -f "$scriptPython2" ]] || { echo "ERREUR : $scriptPython2 introuvable dans $PWD" >&2; exit 1; }
mkdir -p "$outputDir"

for etGtOpen in "${listeEtGtOpen[@]}"; do
  for st2 in "${listeSt2[@]}"; do
    for seuil in "${listeSeuil[@]}"; do
      if "$PYTHON" "$scriptPython1" \
        --round-strike false \
        --n-split 0.85 \
        --n-splits-tscv 6 \
        --target-definition last_morning_close_as_level \
        --limit-feature-dim "$featureDim" \
        --seuil-pos "$seuil" \
        --et-gt-open "$etGtOpen" \
        --st2 "$st2" \
        --et1 "$et1" \
        --output-dir "$outputDir" \
        --nb-worker "$workers"; then

        # Accumulation UNIQUEMENT si le run a réussi
        # (sinon les listes ne correspondent plus aux modèles produits)
        argsEt1+=("$et1")
        argsEt2+=("16:00")  # Valeur fixe
        argsSt1+=("09:30")  # Valeur fixe
        argsSt2+=("$st2")
        argsSeuil+=("$seuil")
      else
        echo "AVERTISSEMENT : échec alpha miner (etGtOpen=$etGtOpen st2=$st2 seuil=$seuil), combinaison ignorée." >&2
      fi
    done
  done
done

# --- Second script avec toutes les listes ---
if (( ${#argsSeuil[@]} == 0 )); then
  echo "ERREUR : aucun run alpha réussi, beta miner non lancé." >&2
  exit 1
fi

echo "Lancement de Beta Miner avec ${#argsSeuil[@]} combinaisons..."

"$PYTHON" "$scriptPython2" \
  --models-dir "$outputDir" \
  --et1 "${argsEt1[@]}" \
  --et2 "${argsEt2[@]}" \
  --st1 "${argsSt1[@]}" \
  --st2 "${argsSt2[@]}" \
  --seuil-pos "${argsSeuil[@]}"
