#!/usr/bin/env bash
# --- Configuration des variables globales ---
set -uo pipefail
export LC_ALL=C                 # force le point décimal (0.999 et non 0,999)

dossierInitial="$PWD"
scriptPath="../../../src/optimizers/quantloop"
scriptPython1="./quant_morning_alpha_miner.py"
scriptPython2="./quant_morning_beta_miner_realtime_and_backtesting.py"

# Paramètres fixes
workers=8
featureDim=12
et1="15:45"
outputDir="quant/miner1__credit_spread_close_level"

# Variables d'environnement
export Q__DISPLAY_RATE=1000

# --- Listes des valeurs variables ---
listeSt2=(
  "10:00" "10:15" "10:30" "10:45"
  "11:00" "11:15" "11:30" "11:45"
  "12:00" "12:15" "12:30" "12:45"
  "13:00" "13:15" "13:30" "13:45"
  "14:00" "14:15" "14:30" "14:45"
  "15:00" "15:15" "15:30"
)
listeSeuil=("0.999" "1.001")
listeEtGtOpen=(0 1)

# Listes pour accumuler les arguments du second script
argsEt1=()
argsEt2=()
argsSt1=()
argsSt2=()
argsSeuil=()

# --- Exécution ---
cd "$scriptPath" || exit 1
trap 'cd "$dossierInitial"' EXIT   # retour au dossier d'origine, même en cas d'erreur

for etGtOpen in "${listeEtGtOpen[@]}"; do
  for st2 in "${listeSt2[@]}"; do
    for seuil in "${listeSeuil[@]}"; do

      python3 "$scriptPython1" \
        --target-definition last_morning_close_as_level \
        --limit-feature-dim "$featureDim" \
        --seuil-pos "$seuil" \
        --et-gt-open "$etGtOpen" \
        --st2 "$st2" \
        --et1 "$et1" \
        --output-dir "$outputDir" \
        --nb-worker "$workers"

      # Accumulation des valeurs pour le second script
      argsEt1+=("$et1")
      argsEt2+=("16:00")   # valeur fixe
      argsSt1+=("09:30")   # valeur fixe
      argsSt2+=("$st2")
      argsSeuil+=("$seuil")

    done
  done
done

# --- Second script avec toutes les listes ---
echo "Lancement de Beta Miner avec les listes d'arguments accumulées..."

python3 "$scriptPython2" \
  --models-dir "$outputDir" \
  --et1 "${argsEt1[@]}" \
  --et2 "${argsEt2[@]}" \
  --st1 "${argsSt1[@]}" \
  --st2 "${argsSt2[@]}" \
  --seuil-pos "${argsSeuil[@]}"