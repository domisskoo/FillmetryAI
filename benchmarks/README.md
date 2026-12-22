# CPU benchmark

Experiment na 24 generovaných scénách sim1 s indexy 0–23. Linux x86‑64, limit dvou CPU, Python 3.12, ORT CPU se dvěma vlákny, OpenCV s jedním. Každý režim běžel v novém procesu. Latence zahrnuje dekódování, inicializaci při prvním volání, inference, geometrii a diagnostiku. Nezahrnuje HTTP ani čtení souborů. Paměť je maximální RSS procesu včetně Pythonu. Všechny varianty dostaly nominální kapacitu simulace. OCR a druhý pohled byly vypnuty.

| Varianta | Nalezený profil | Výsledek bez kontroly | Odhad včetně kontroly | IoU lahve | IoU náplně | MAE ml u odhadů | P50 / P95 ms | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NanoDet FAST | 15 | 4 | 6 | .562 | .294 | 8.55 | 106 / 145 | 235 |
| NanoDet ACCURATE | 17 | 4 | 6 | .634 | .286 | 8.18 | 213 / 313 | 236 |
| NanoDet AUTO | 17 | 4 | 6 | .640 | .292 | 8.75 | 190 / 393 | 235 |
| MobileNet pilot AUTO | 22 | 3 | 3 | .826 | .139 | 9.95 | 72 / 117 | 216 |

**Ve výchozím AUTO chyběl odhad u 18 z 24 scén.** MAE bez případů vyžadujících kontrolu je 10,42 ml jen na čtyřech scénách. Podmnožiny úspěšných snímků se mezi metodami mohou lišit. IoU zahrnuje i nenalezené masky jako prázdné, případy s prázdným sjednocením vynechává. IoU náplně měří výslednou rekonstrukci z hladiny. Chyba hladiny se počítá jen tam, kde existuje odhad a viditelná anotace. Jde o zlomek výšky, který v simulaci zahrnuje i chybu perspektivy. Vývojová sada byla použita k úpravě pravidel pro dno a uzávěr. Výsledky nelze přenášet na reálné lahve ani ARM64.

U šesti měřitelných scén AUTO mělo prosté násobení kapacity relativní výškou MAE 117,31 ml. MLP zvýšila chybu geometrie z 8,75 na 25,76 ml. Zůstává vypnutá. Měření MLP v JSON má vypnuté masky a jeho čas nezahrnuje korekční síť. Kompletní souhrny obsahuje [synthetic.json](synthetic.json). Skript navíc vypisuje skupiny. Pro malý vzorek nemají percentily a pokrytí statistickou průkaznost.

## Reprodukce

Spouštějte z kořene po instalaci podle README. Do pilotního tréninku vstoupil samostatný manifest 96 scén, z nich 61 train, 20 validation a 15 odložených. MLP se učí jen na řádcích s příznaky. U pilotu byl na jednom validačním vzorku maximální rozdíl logitů po exportu 0,00001955, u regrese 7,45e-9. Není to ověření původního NanoDet PyTorch proti ONNX. Používáme přímo upstream ONNX.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CPU_THREADS=2
mkdir -p data runs
python -m training.synthetic data > data/sim.jsonl
for m in FAST AUTO ACCURATE; do
  python -m training.evaluate data/sim.jsonl --split all --masks --mode "$m" > "runs/$m.json"
done
python -m training.synthetic data --start 100 --count 96 > data/dev.jsonl
python -m training.train data/dev.jsonl runs/pilot --epochs 8 --batch 8
SEG_MODEL=runs/pilot/pilot.onnx python -m training.evaluate data/sim.jsonl --split all --masks
python -m training.evaluate data/dev.jsonl --split all --features data/dev-features.jsonl
python -m training.train data/dev-features.jsonl runs/residual --epochs 25 --regression
python -m training.evaluate data/sim.jsonl --split all --regressor runs/residual/residual.onnx
```

Pro nezávislé ověření použijte na A1 samostatný běh s reálným manifestem a výchozím přepínačem test. Vyhraďte celé neviděné designy. Každý stav zvažte po odečtu táry a převeďte podle hustoty a teploty konkrétního nápoje. Zachovejte i neprůhledné a chybné snímky. Vyhodnoťte četnost neoprávněného automatického přijetí i přesnost na stejné množině vstupů. Cíle MAE pod 20 ml u vhodných snímků a 10 ml v kontrolovaných podmínkách zůstávají neprokázané.
