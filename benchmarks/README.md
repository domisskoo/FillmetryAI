# Měření verze 0.2

[Výsledky a interpretace](../PHASE2_REPORT.md) · [Naměřená data](phase2.json) · [Příprava vah a Cycles](../training/README.md)

Příkazy spusťte z kořene po instalaci, stažení NanoDet a aktivaci prostředí. Každý proces běží zvlášť. Pro první srovnání použijte na stejných manifestech také checkout d5a5e0c v samostatném adresáři s vlastním prostředím. Výchozí --split test používá hash rodiny. Zde jsou celé rozsahy výslovně předem oddělené, proto používáme --split all. V žádné z těchto sond se automaticky nedosazuje správná hladina ani tvar.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CPU_THREADS=2
unset SEG_MODEL SEG_SHA256
mkdir -p data runs
python -m training.synthetic data --count 24 > data/sim.jsonl
python -m training.synthetic data --start 5000 --count 120 > data/hold.jsonl
python -m training.synthetic data --start 8000 --count 160 > data/blind.jsonl
for set in sim hold blind ray/resumed single/set check/set; do
  python -m training.evaluate "data/$set.jsonl" --split all --masks > "runs/${set//\//-}.json"
done
for m in FAST AUTO ACCURATE; do
  python -m training.evaluate data/sim.jsonl --split all --masks --mode "$m" > "runs/$m.json"
done
for f in runs/surface2/surface2.onnx runs/distilled/distilled.onnx runs/int8.onnx; do
  SEG_MODEL="$f" SEG_SHA256="$(sha256sum "$f" | cut -d' ' -f1)" python -m training.evaluate data/sim.jsonl --split all --masks > "$f.json"
done
python -m training.evaluate data/dev2.jsonl --split all --features data/fdev.jsonl
python -m training.evaluate data/blind.jsonl --split all --features data/fblind.jsonl
python -m training.regression data/fdev.jsonl data/fblind.jsonl
python -m training.train data/fdev.jsonl runs/mlp2 --regression --epochs 25 --batch 16
python -m training.evaluate data/blind.jsonl --split all --regressor runs/mlp2/mlp2.onnx
```

Jména sim, hold a blind v JSON označují 24, 120 a 160 snímků sim1. Na sadě hold jsme odhalili chyby na etiketách. Blind se nepoužila pro učení, její výsledky jsme viděli před dodatečnou kontrolou odlesků. Slouží nyní k regresnímu srovnání. Sady ray, single a check odpovídají výše uvedeným manifestům Cycles. Old je reprodukce d5a5e0c. BeforeGuard označuje průběžnou verzi před ochranou proti odleskům, beforeLabel před kontrolou etiket. Idle označuje izolované měření na 24 snímcích. Ostatní běhy mohly sdílet CPU s renderováním či testy. Nové trénování po změně loss nebo závislostí nezaručuje stejný hash. Historické modelové experimenty SAM a první regrese použily verzi před kontrolou odlesků.

Souhrn **accepted** zahrnuje jen status success, **geometry** zahrnuje také číselné výsledky ke kontrole. **Manual** zahrnuje i žádosti o ruční hladinu bez čísla. **Rejected** ve verzi 0.2 zahrnuje nemožnost měření a žádost o nový snímek. Starý rejected znamenal chybějící číslo. **Wrong** značí automatické přijetí při chybě přes 20 ml nebo neviditelné referenční hladině. Uvádíme podíl na všech vstupních snímcích i na přijatých. IoU prázdného sjednocení je vynecháno, chybějící predikce se počítá jako prázdná maska. Chyba hladiny se vztahuje na viditelnou anotaci s číselným výsledkem. Interval se vyhodnocuje u všech číselných odhadů. Čas zahrnuje zpracování bajtů po výsledek, případně diagnostiku, bez HTTP a bez následné regresní korekce. RSS je maximum celého procesu. U SAM se učitel inicializuje před časováním. JSON je zkrácený o jednotlivé snímky a většinu skupin. Příkazy generují plné reporty.

# Historický benchmark d5a5e0c (spouštět na daném commitu)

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
