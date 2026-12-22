# Trénování a správa modelů

Pracujte z kořene repozitáře. Trénování je oddělené od produkčního obrazu.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-cpu.txt -e '.[train,test]'
mkdir -p data runs
python -m training.synthetic data --count 96 --start 100 > data/dev.jsonl
python -m training.train data/dev.jsonl runs/pilot --batch 8 --epochs 8 --lr .001 --freeze 1
python -m training.train data/dev.jsonl runs/pilot --resume --epochs 10
SEG_MODEL=runs/pilot/pilot.onnx SEG_SHA256=$(sha256sum runs/pilot/pilot.onnx | cut -d" " -f1) python -m training.evaluate data/dev.jsonl --masks > runs/report.json
```

Na NVIDIA nahraďte první příkaz kompatibilní variantou PyTorch s CUDA. AMP se zapne při dostupnosti CUDA. První běh stáhne torchvision MobileNetV3 Small, přepínač --scratch začíná s náhodnými váhami. Backbone se po --freeze epochách odemkne. Trénink mění jas a zrcadlí společně masku s obrazem. Výchozí --loss hybrid kombinuje Dice, focal a 0,4 × BCE nad anotovanými třídami. Surface má trojnásobnou váhu. Alternativou je --loss bce. ReduceLROnPlateau půlí learning rate, gradienty omezuje --clip 2. Sleduje validační ztrátu a IoU po třídách v metrics.jsonl a skončí po --patience epochách bez zlepšení. Výchozí --seed je 42. Stejnost napříč hardwarem se negarantuje.

Výstupní adresář pojmenujte unikátní verzí. last.pt obsahuje stav pro pokračování, best.pt nejlepší validaci. ONNX opset 17 se exportuje automaticky na konci a kontroluje se až na pěti validačních vzorcích proti PyTorch. Výstup segmentace má nezávislé logity 1×11×256×256, vstup RGB float32 NCHW v rozsahu 0–1. Pro nasazení je nutné validovat všechny používané kanály. Trénink pouze na masce nádoby nenechává ostatní hlavy použitelné.

## Změna dat a distilace

Při --resume zachovejte stejný experiment, manifest i soubory a použijte cílový celkový počet epoch. Nové snímky vyžadují nový adresář a --init-checkpoint. Převezmou se váhy a historie, optimizer a plánovač začnou znovu. Pro experiment surface2 použijte pilot po osmi epochách před volitelným resume. Původní pilot pocházel z verze d5a5e0c, dnešní výchozí loss se liší.

```bash
python -m training.synthetic data --start 1000 --count 320 > data/dev2.jsonl
python -m training.train data/dev2.jsonl runs/surface2 --init-checkpoint runs/pilot/best.pt --epochs 12 --batch 8 --freeze 0 --lr .0006
python -m training.quantize runs/surface2/surface2.onnx data/dev2.jsonl runs/int8.onnx
bash scripts/sample-imports.sh
```

INT8 QDQ kalibruje Conv na prvních nejvýše 64 trénovacích snímcích. Tento export poškodil přesnost a zůstává mimo registr. Importní test stáhne oficiální příklady ze zafixované revize a ověří počty pixelů a dostupnost hloubky. Ověřte oprávnění k dalšímu užití.

Volitelný SAM2 Small je náročný učitel pro vývoj. Prohlédněte před spuštěním [licence](../RESEARCH.md) a externí kód. Příkazy níže používají krátký výřez pro kontrolu pipeline. Pro větší experiment použijte celý manifest, validační skupiny učitel neanotuje. Cache oddělte podle checkpointu a předzpracování. Ve vstupu nepoužívejte held-out snímky.

```bash
python -m pip install hydra-core iopath tqdm
bash scripts/teacher.sh
head -12 data/dev2.jsonl > data/teachers.jsonl
PYTHONPATH="$PWD/models/sam/runtime" python -m training.sam_teacher models/sam/model_small.torch data/teachers.jsonl data/teacher
python -m training.train data/teachers.jsonl runs/distilled --init-checkpoint runs/surface2/best.pt --epochs 1 --teacher-cache data/teacher --lr .0001
PYTHONPATH="$PWD/models/sam/runtime" python -m training.evaluate data/sim.jsonl --sam models/sam/model_small.torch --mode FAST --masks --split all
```

Cache podle SHA snímku přidává 20 % měkkého cíle k existující anotaci. Filled lze přiřadit k liquid jen u simulace kapaliny nebo explicitního liquid_only. Alternativně lze předat --teacher a --teacher-sha pro kompatibilní jedenáctikanálový ONNX. Nikdy nenačítejte nedůvěryhodné checkpointy.

## Dataset

Manifest JSONL uvádí jeden snímek na řádku, cesty jsou relativní k manifestu nebo absolutní. Verze je identifikovaná SHA‑256 manifestu. Uchovávejte neměnné verze obrazů a anotací, změnu obsahu zaznamenejte do pole version. Ukázkový řádek pro ověřené fyzické měření má tento tvar.

```json
{"image":"a.png","annotation":"a.npz","classes":["bottle","interior","liquid"],"group":"design-8","bottle_id":"unit-51","level":0.41,"visible":true,"nominal_capacity_ml":700,"actual_ml":425,"source":"measured","shape":"elliptical","height_mm":287,"lighting":"diffuse","glass":"green","transparency":"transparent","version":"lab-1"}
```

NPZ obsahuje masks uint8 11×H×W s hodnotami 0/1 v pořadí bottle, liquid, interior, neck, shoulder, base, cap, label, transparent, occluded, surface. Překryvy jsou povolené. Chybějící anotace vyplňte nulami a vynechte v classes. Obrys lze získat z masky. Level je vzdálenost od vršku dělená výškou lahve. Skutečné ml patří pouze k measured nebo simulation. Pro segmentační data lze ml vynechat. Pro měřený benchmark musí být visible explicitní boolean a 0 ≤ actual_ml ≤ nominal_capacity_ml. Duplicitní obrazová data mezi skupinami se odmítají.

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

## Blender Cycles

Ověřeno s Blenderem 4.3.2 v PATH. Jeden proces používá jedno CPU vlákno. Vyhraďte samostatný adresář pro každé nastavení, přesměrování do nového manifestu ponechá existující rendery beze změny. Každý dokončený snímek má JSON, PNG, NPZ a log. Při přerušení zopakujte příkaz se stejnou cestou a parametry. Kontrola volného místa je lokální pojistka, pro větší dávky sledujte také kvóty a místo pro všechny workery.

```bash
mkdir -p data/ray data/single data/check
python -m training.render data/ray --size 256 --count 12 --workers 2 > data/ray/resumed.jsonl
python -m training.render data/single --size 256 --count 12 --background single > data/single/set.jsonl
python -m training.render data/check --start 100 --size 384 --count 12 --background single > data/check/set.jsonl
python -m training.evaluate data/check/set.jsonl --split all --masks
```

--start a --count určují rozsah seedů. Pozadí bar a single se stejným seedem patří do stejné skupiny. Pro objem se sčítají orientované objemy tetraedrů uzavřeného meshe. Hloubka je délka paprsku k vnějšímu povrchu v mm. Masky jsou geometrické projekce včetně částí za etiketou, paprsky pro anotace se nelámou. Surface je pás u projekce středu hladiny. Viditelnost podle průniku masek může přecenit optickou čitelnost. Sklo a tekutinu renderuje Cycles s refrakcí. Jde o procedurální kulisy s omezeným počtem vzorků.

## Korekce a nasazení

training.feedback.Feedback přijímá původní Result, cestu image, bottle_id, group, corrected_level, confirmed_capacity_ml, remaining_ml, evidence, reason a příznaky consent a approved. Samostatná aplikace může se souhlasem uložit model_dump_json() jako řádek. Funkce export(source, out) v tomto modulu vytvoří nový JSONL jen z odsouhlasených a schválených záznamů. Estimated nikdy nevytváří skutečné ml. Pro trénink segmentace doplňte masky, pro regresi ověřené měření a příznaky. Výchozí API tuto cestu nevolá.

Každý nový export ukládá vedle ONNX soubor .exposure.json s kontrolním součtem a skupinami, ID lahví a hashi snímků použitými pro trénink i validaci včetně předků. Přenášejte jej zabezpečeně. Starší rodič bez historie dovoluje výzkumný fine-tuning, automatickou aktivaci blokuje. U externích učitelů ověřte zdroje samostatně. Ručně kontrolujte podobné snímky v různých zdrojích, binární hash nezachytí jiné kódování téže fotografie.

[Postup porovnání, schválení a rollbacku](../OCI.md). Služba sama nespouští trénink ani výměnu vah.
