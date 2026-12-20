# --- Configuration des variables globales ---
$dossierInitial = Get-Location
$scriptPath = "..\..\..\src\optimizers\quantloop"
$scriptPython1 = ".\quant_morning_alpha_miner.py"
$scriptPython2 = ".\quant_morning_beta_miner_realtime_and_backtesting.py"

# Paramètres fixes du script
$workers = 4
$featureDim = 14
$nsplit = 0.7
$outputDir = "quant\miner1__trader_strategy"
$seuilUp = 0.00050
$seuilDown = -0.00050

# Variables d'environnement
$env:Q__DISPLAY_RATE = 1000

# --- Définition des plages horaires ---
$st1 = "09:30"

# Heures de début et de fin pour la variation de st2
$startDateTime = [datetime]"10:00"
$endDateTime   = [datetime]"11:00"

# Listes pour accumuler les arguments du second script
$argsEt1 = @()
$argsEt2 = @()
$argsSt1 = @()
$argsSt2 = @()
$argsSeuilUp = @()
$argsSeuilDown = @()

# --- Exécution du script ---
Set-Location $scriptPath

# Boucle principale qui incrémente de 5 minutes en 5 minutes
for ($current = $startDateTime; $current -le $endDateTime; $current = $current.AddMinutes(5)) {

    # Formatage des variables de temps
    $st2 = $current.ToString("HH:mm")
    $et1 = $current.AddMinutes(1).ToString("HH:mm")
    $et2 = $current.AddMinutes(65).ToString("HH:mm") # Garde le décalage de +1h04 par rapport à et1

    Write-Host "--------------------------------------------------" -ForegroundColor Cyan
    Write-Host "Exécution pour: --st1 $st1 --st2 $st2 --et1 $et1 --et2 $et2" -ForegroundColor Cyan
    Write-Host "--------------------------------------------------" -ForegroundColor Cyan

    # Lancement du premier script (seuil-pos 0.00050 / et-gt-open 1)
    python $scriptPython1 --style-execution trader_style --target-definition last_morning_close_as_level --limit-feature-dim $featureDim --n-split $nsplit --seuil-pos $seuilUp  --et-gt-open 1 --st1 $st1 --st2 $st2 --et1 $et1 --et2 $et2 --output-dir $outputDir --nb-worker $workers

    # Lancement du second script (seuil-pos -0.00050 / et-gt-open 0)
    python $scriptPython1 --style-execution trader_style --target-definition last_morning_close_as_level --limit-feature-dim $featureDim --n-split $nsplit --seuil-pos $seuilDown --et-gt-open 0 --st1 $st1 --st2 $st2 --et1 $et1 --et2 $et2 --output-dir $outputDir --nb-worker $workers

    # 2. Accumulation des valeurs pour le second script
    $argsEt1 += $et1
    $argsEt2 += $et2
    $argsSt1 += $st1
    $argsSt2 += $st2
    $argsSeuilUp += [string]$seuilUp
    $argsSeuilDown += [string]$seuilDown
}

# --- Exécution du second script avec tous les arguments en liste ---
Write-Host "Lancement de Beta Miner avec les listes d'arguments accumulees..."

$cmd3 = "python $scriptPython2 --models-dir $outputDir --et1 $argsEt1 --et2 $argsEt2 --st1 $argsSt1 --st2 $argsSt2 --seuil-pos $argsSeuilUp $argsSeuilDown -0.00050 --style-execution trader_style"
Write-Host "`n[Exécution] $cmd3" -ForegroundColor Cyan
& cmd /c $cmd3

# Retour au dossier d'origine
Set-Location $dossierInitial
