# Trénování a správa modelů

Pracujte z kořene repozitáře. Trénování je oddělené od produkčního obrazu.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[train,test]'
mkdir -p data runs
python -m training.synthetic data --count 96 --start 100 > data/dev.jsonl
python -m training.train data/dev.jsonl runs/pilot --batch 8 --epochs 8 --lr .001 --freeze 1
python -m training.train data/dev.jsonl runs/pilot --resume --epochs 10
SEG_MODEL=runs/pilot/pilot.onnx python -m training.evaluate data/dev.jsonl --masks > runs/report.json
```

Na NVIDIA nahraďte první příkaz kompatibilní variantou PyTorch s CUDA. AMP se zapne při dostupnosti CUDA. První běh stáhne torchvision MobileNetV3 Small, přepínač --scratch začíná s náhodnými váhami. Backbone se po --freeze epochách odemkne. Trénink mění jas a zrcadlí společně masku s obrazem. Sleduje validační BCE jen nad přítomnými třídami a skončí po --patience epochách bez zlepšení. Výchozí --seed je 42. Stejnost napříč hardwarem se negarantuje.

Výstupní adresář pojmenujte unikátní verzí. last.pt obsahuje stav pro pokračování, best.pt nejlepší validaci. ONNX opset 17 se exportuje automaticky na konci a kontroluje se na jednom validačním vzorku proti PyTorch. Výstup segmentace má nezávislé logity 1×11×256×256, vstup RGB float32 NCHW v rozsahu 0–1. Pro nasazení je nutné validovat všechny používané kanály. Trénink pouze na masce nádoby nenechává ostatní hlavy použitelné.

## Dataset

Manifest JSONL uvádí jeden snímek na řádku, cesty jsou relativní k manifestu nebo absolutní. Verze je identifikovaná SHA‑256 manifestu. Uchovávejte neměnné verze obrazů a anotací, změnu obsahu zaznamenejte do pole version. Ukázkový řádek pro ověřené fyzické měření má tento tvar.

```json
{"image":"a.png","annotation":"a.npz","classes":["bottle","interior","liquid"],"group":"design-8","bottle_id":"unit-51","level":0.41,"visible":true,"nominal_capacity_ml":700,"actual_ml":425,"source":"measured","shape":"elliptical","height_mm":287,"lighting":"diffuse","glass":"green","transparency":"transparent","version":"lab-1"}
```

NPZ obsahuje masks uint8 11×H×W s hodnotami 0/1 v pořadí bottle, liquid, interior, neck, shoulder, base, cap, label, transparent, occluded, surface. Překryvy jsou povolené. Chybějící anotace vyplňte nulami a vynechte v classes. Obrys lze získat z masky. Level je vzdálenost od vršku dělená výškou lahve. Skutečné ml patří pouze k measured nebo simulation. Pro segmentační data lze ml vynechat.

Jedno fyzické bottle_id nesmí mít různé group. Group musí označovat celou rodinu designu včetně různých exemplářů. SHA‑256 skupiny rozděluje příklady přibližně 70/20/10. Před finálním testem zkontrolujte zastoupení dosud neviděných tvarů a identitu snímků napříč zdroji. Importy bez důvěryhodné identity jsou omezeny na train. Spojte je s vlastním manifestem v témže adresáři obsahujícím i validační data.

```bash
python -m training.dataset /datasets/LabPics data > data/lab.jsonl
python -m training.transproteus /datasets/TransProteus data > data/trans.jsonl
python -m training.coco /datasets/LiquiContain/_annotations.coco.json data groups.json > data/coco.jsonl
```

COCO importuje polygony uvedených tříd, soubor groups.json mapuje názvy souborů na objekty s group a bottle_id. Nezahrnuté soubory přeskočí. Pro jednotlivé importy COCO použijte oddělené adresáře kvůli kolizím ID. Importéry LabPics a TransProteus pokrývají uvedená schémata, nebyly otestovány na celých vzdálených archivech. Zkontrolujte počet řádků a vizuálně několik párů před trénováním. [Zdroje a podmínky](../RESEARCH.md).

## Simulace a regrese

Generátor používá průřezy superelips, 512 vrstev, proměnnou stěnu, dno a tvar hrdla. Objem v ml integruje z vnitřních poloos v mm. NPZ ukládá i radii, exponent a aproximovanou hloubku předního povrchu v mm. Projekce je aproximovaná podle roviny středu vrstvy. Přesná anotace level je v souřadnicích virtuální lahve. Odlesky a refrakce jsou aproximace posunem pozadí. Simulace nepokrývá fyzikálně přesný průchod světla sklem. Pro rozsáhlou generaci rozdělte --start a --count do nepřekrývajících se rozsahů, pište samostatné manifesty a zajistěte místo na disku. Snímky vznikají postupně.

[Reprodukce benchmarku](../benchmarks/README.md) ukazuje generování příznaků i trénink MLP. Její vstupy jsou objemový podíl, hladina, riziko, poměr maximální šířky k výšce, full a kapacita v litrech. Učí se reziduum podílu, výsledek je omezen na 0–100 %. Vytvářejte příznaky pouze ze zmrazeného modelu nebo predikcí mimo trénovací fold. Nikdy nezahrnujte ruční hladinu mezi automatické vstupy benchmarku. Výchozí test vyhodnotí jen skupiny test. Přepínač --split all patří pouze k vývojovým sondám či generování příznaků. MLP se nepoužívá v produkci.

## Korekce a nasazení

training.feedback.Feedback přijímá původní Result, cestu image, bottle_id, group, corrected_level, confirmed_capacity_ml, remaining_ml, evidence, reason a příznaky consent a approved. Samostatná aplikace může se souhlasem uložit model_dump_json() jako řádek. Funkce export(source, out) v tomto modulu vytvoří nový JSONL jen z odsouhlasených a schválených záznamů. Estimated nikdy nevytváří skutečné ml. Pro trénink segmentace doplňte masky, pro regresi ověřené měření a příznaky. Výchozí API tuto cestu nevolá.

Pro porovnání vytvořte dva reporty nad totožným reálným testovacím manifestem ve stejném režimu. Před aktivací ověřte práva, chyby na společných snímcích a chování při odmítnutí. Lokální registr kontroluje shodu SHA modelu, MAE přijatých výsledků a podíl úspěchů, spustí pytest a přepne symbolický odkaz.

```bash
python -m training.registry models/registry runs/v2/v2.onnx runs/old.json runs/new.json
export SEG_MODEL="$PWD/models/registry/current.onnx"
# Po další úspěšné výměně lze obnovit předchozí segmentátor
python -m training.registry models/registry rollback
```

Po přepnutí restartujte službu. Uchovejte originální soubory modelů. Při prvním přechodu z NanoDet stačí pro návrat odebrat SEG_MODEL. Neprovádí se automatické přeučení ani nasazení.
