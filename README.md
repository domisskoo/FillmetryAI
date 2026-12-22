# FillmetryAI · Universal Bottle Volume Estimation Engine

Samostatná Python knihovna, CLI a FastAPI služba pro odhad zbylého objemu ze snímku stojící lahve. Nepotřebuje databázi produktů ani externí inference API.

**Verze 0.2 je určena pro ověřování s lidskou kontrolou.** Na původních 24 jednoduchých simulacích přijal AUTO 19 výsledků proti původním čtyřem. Na 12 náročnějších scénách z Blenderu s jedinou lahví prošel po opravě jen jeden. Automatické inventury vyžadují nezávislou validaci na skutečných lahvích.

[Audit a výsledky](PHASE2_REPORT.md) · [OCI a modely](OCI.md) · [Reprodukce](benchmarks/README.md) · [Trénink](training/README.md) · [Licence](RESEARCH.md) · [NanoDet](THIRD_PARTY_NOTICES.md)

## Rychlý start na Ubuntu

Ověřeno na Linuxu x86‑64 s Pythonem 3.12. Pro Ampere A1 použijte Ubuntu 24.04 ARM64, 2 OCPU a 12 GB RAM. Binární závislosti pro CPython 3.12 a aarch64 byly vyřešeny pomocí uv. CI ověřuje běh na Linux ARM64 včetně Dockeru. Výkon A1 zatím není změřen.

```bash
sudo apt-get update
sudo apt-get install -y python3-venv tesseract-ocr tesseract-ocr-eng
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-cpu.txt -e '.[test]'
python -m bottle_volume.models
python -m pytest -q
mkdir -p data
python -m training.synthetic data --count 24 > data/sim.jsonl
fillmetry data/s0000014.png --nominal-capacity-ml 700 --out runs/demo
```

Instalátor stáhne skutečný NanoDet z OpenCV Zoo a před zápisem do models/nano.onnx ověří SHA‑256. Inference funguje offline. Výchozí MODEL_DIR je relativní k aktuálnímu adresáři. Při spuštění odjinud nastavte absolutní cestu. Test ONNX se bez checkpointu přeskočí. Produkční instalace používá samotné `pip install -c constraints-cpu.txt .` a systémový Tesseract.

Demo záměrně používá zadanou kapacitu 700 ml. Pro benchmark se používá kapacita ze simulované geometrie. CLI uloží result.json, annotated.png, masky PNG a orientační interior.obj. Každé analýze přidělte vlastní výstupní adresář. Bez --out vypíše souhrn na stdout.

## Jak fotografovat

Zachyťte celou jednu svislou láhev včetně uzávěru a dna s malým okrajem. Použijte rozptýlené světlo, jednoduché kontrastní pozadí a fotoaparát v úrovni hladiny. Je-li to možné, natočte etiketu stranou. Volitelný druhý pohled pořiďte po otočení lahve kolem svislé osy zhruba o 90 stupňů. Oba snímky musí zobrazovat tutéž láhev. Druhý pohled poskytuje hloubkový profil, hladina vychází z prvního snímku.

```bash
fillmetry front.jpg --second side.webp --mode ACCURATE --nominal-capacity-ml 700 --out runs/bottle
fillmetry front.jpg --level .48 --height-mm 295 --no-ocr --shape elliptical
```

## Python

```python
from pathlib import Path
from bottle_volume.engine import Engine, recalculate

engine = Engine()
result = engine.analyze(Path("data/s0000014.png").read_bytes(),
                        nominal_capacity_ml=700, mode="AUTO", diagnostics=True)
print(result.status, result.estimated_remaining_ml, result.warnings)
if result.profile:
    corrected = recalculate(result.profile, level=0.52, nominal_capacity_ml=700)
    print(corrected.estimated_remaining_ml)
```

Souřadnice level a full se měří shora dolů v rámci výšky obrysu lahve. Nula je vrchol, jednička dno. V obrazu po EXIF a případné korekci objektivu platí `level = (pixel_y * metrics.scale_xy[1] - metrics.top) / metrics.height`. Výstupní masky a kontura používají zmenšený obraz. Původní bajty se nemění. Při přepočtu pošlete kapacitu znovu, profil ji neobsahuje.

## API a Docker

**Compose má standardně REQUIRE_REVIEW=1.** Služba zachová číselný odhad a místo automatického přijetí vrátí manual_review_required s důvodem deployment_review_policy. Na jedné z nových scén Cycles vznikla chyba 554,49 ml. Pro spuštění samotného Uvicornu se stejnou pojistkou nastavte tuto proměnnou také. Python knihovna a CLI umožňují měřit původní rozhodnutí algoritmu. Klient nemůže pravidlo serveru vypnout.

```bash
export API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
REQUIRE_REVIEW=1 ENV=production uvicorn bottle_volume.api:app --host 127.0.0.1 --port 8000
# Alternativně ve stejném prostředí s nastaveným API_KEY
docker compose up --build -d
```

```bash
curl -fsS http://127.0.0.1:8000/ready
curl -fsS -H "X-API-Key: $API_KEY" -F photo=@front.jpg -F second=@side.jpg \
  -F mode=AUTO -F nominal_capacity_ml=700 -F diagnostics=true \
  http://127.0.0.1:8000/v1/analyze > analysis.json
python -c 'import json; r=json.load(open("analysis.json")); print(json.dumps(dict(profile=r["profile"],profile_signature=r["profile_signature"],level=.52,nominal_capacity_ml=700)))' > correction.json
curl -fsS -H "X-API-Key: $API_KEY" -H 'Content-Type: application/json' \
  --data-binary @correction.json http://127.0.0.1:8000/v1/recalculate
```

| Endpoint | Význam |
|---|---|
| GET /health | dostupnost procesu |
| GET /ready | ověření načtení hlavního modelu a produkčního klíče |
| GET /v1/model-info | verze, třídy, runtime a stav kalibrace |
| POST /v1/analyze | multipart, povinné photo, volitelné second, nominal_capacity_ml, mode, diagnostics, ocr, shape, level, full, height_mm, marker_mm, camera, min_reliability |
| POST /v1/recalculate | JSON s profile, level, volitelným profile_signature a nominal_capacity_ml, bez přístupu k fotografii |

JPEG, PNG nebo WebP. Limit MAX_BYTES je 10 MB na snímek, MAX_PIXELS 20 milionů. Vyžaduje se Content-Length. API vrací diagnostické PNG v Base64. Bez klíče lze pracovat pouze při explicitním ENV=local na loopbacku. V produkci je povinný kromě sond. Služba neukládá snímky trvale. Multipart může využít dočasné soubory v /tmp. Odpovědi s diagnostikou obsahují obrazová data, neukládejte je do přístupových logů. Podpis HMAC pokrývá celý profil včetně původu a předpokladů, je platný pouze v témže procesu do restartu. Podepsaný profil dostane verified_profile, změněný podpis HTTP 422 a nepodepsaný profil client_profile. Opravená hladina i znovu zadaná kapacita jsou ruční vstupy. API vždy požaduje kontrolu přepočtu.

| status | Význam |
|---|---|
| success | výsledek v ml, ověřte také provenance a capacity_source |
| relative_success | pouze procenta |
| manual_review_required | nutná kontrola, odhad může chybět |
| second_image_required | pořiďte nový snímek s lepším záběrem |
| measurement_impossible | měření se nezdařilo |

Sledujte warnings a second_image_recommended. min_reliability v rozsahu 0–1 (výchozí 0,42) může zpřísnit automatické přijetí. Základní pojistky zůstávají aktivní. Skóre není pravděpodobnost. HTTP 401 značí chybějící oprávnění, 413 velikost, 422 neplatný vstup, 429 obsazený slot či limit, 503 nedostupný model či klíč a 504 timeout.

## Metoda a její limity

1. Pillow ověří rozměry před dekódováním a aplikuje EXIF. OpenCV připraví kopii do 640 px ve FAST nebo 1400 px v ACCURATE. Volitelné camera je JSON např. `{"intrinsics":[1200,1200,640,480],"distortion":[0,0,0,0,0]}` v pořadí fx, fy, cx, cy a k1, k2, p1, p2, k3. Parametry musejí odpovídat oběma orientovaným snímkům. Náklon a změna šířky jsou jen indikátory perspektivy.
2. NanoDet lokalizuje COCO bottle v 416 px, Pro čisté pozadí ověřuje uzavřenou siluetu s hrdlem, jinak používá GrabCut v ROI. ACCURATE může využít čistý obrys bez boxu při podpoře menisku. Segmenter lze předat do Engine jako funkci (rgb, accurate, model) s model=None nebo dvojicí (Path, SHA256) vracející masku, skóre a slovník pravděpodobnostních map. SEG_MODEL se SEG_SHA256 nahradí NanoDet vlastním jedenáctikanálovým ONNX. Všechny cesty k modelům nastavuje provozovatel.
3. V pruhu uvnitř obrysu se vyhodnotí CLAHE, Sobel, Canny, změna barev, sytosti a textury. Volitelné masky kapaliny a povrchu přidají důkaz. RANSAC ověří podporu linie. ACCURATE přidává zrcadlení, Hough a kvadratickou aproximaci menisku. AUTO při odmítnutí nebo kontrole zopakuje FAST v ACCURATE, porovná dostupné kandidáty a při rozporu vyžádá kontrolu. Zóna prvních 11,5 % a posledních 11 % je chráněna před záměnou uzávěru a dna. Plné a téměř prázdné lahve často vyžadují ruční zadání. Silné hrany etiket nebo odlesků mohou stále způsobit chybu a čiré rozhraní může zaniknout.
4. Profil je sestaven shora po pixelech nebo přibližně po milimetrech. Každá vrstva má šířku, hloubku, tloušťku stěny a plošný faktor. Součet width × depth × factor × dh pod hladinou interpolujeme mezi hranicemi. Křivka roste směrem ode dna, v poli shora klesá. Hrany a volitelná vnitřní maska korigují výchozí tloušťku 2,7 % a polohu dna 96 %. Původní hladinu odvozujeme z hrdla v pásmu 8–15 % výšky od vrchu. Jde o předpoklady. Šířka jediné siluety neurčuje hloubku ani rohy. K dispozici jsou cylindrical, conical, spherical, elliptical, flat_flask, irregular a rounded_rectangular ze dvou pohledů a ručně volitelné rectangular. OBJ je aproximace vnitřku. Volitelný DEPTH_MODEL očekává vlastní export Depth Anything V2 Small NCHW 518 × 518 a jedinou relativní mapu. Slouží pouze pro diagnostiku v ACCURATE. Specializovaná neuronová XYZ rekonstrukce zatím chybí.
5. Ruční kapacita má přednost před Tesseractem. Jediný OCR kandidát je předběžný a vyžaduje potvrzení, více kandidátů zůstane bez výběru. Kapacita násobí poměr aktuálního objemu vůči full, nejvýše jedna. Bez ní lze použít výšku celé lahve nebo jeden ArUco DICT_4X4_50 ve stejné rovině se zadanou délkou strany. Objem v mm³ dělíme tisícem. Jinak vracíme pouze procenta.
6. Monte Carlo mění polohu hladiny, původní naplnění, tloušťku skla, profil hloubky, perspektivu, kapacitu z OCR a dno. Rozsah vychází z 5. a 95. percentilu 48 nebo 256 simulací a zahrnuje bodový odhad. Interval není kalibrovaný. Úrovně low a medium jsou pravidla pro třídění, high je rezervováno do validace. Zcela neprůhlednou láhev nelze z RGB spolehlivě změřit ani vždy rozpoznat.

## Oracle Cloud

Použijte VM.Standard.A1.Flex a Docker Engine s Compose. Dockerfile používá nativní multiarch základ python:3.12-slim. Na A1 spusťte compose a zkontrolujte /ready. Při cross buildu potřebujete Buildx s ARM workerem nebo QEMU a `docker buildx build --platform linux/arm64 --load -t fillmetry:arm64 .`. Nejdříve proveďte CPU benchmark z uvedeného návodu. V privátní síti povolte příchozí spojení jen z reverzní proxy s TLS, limitem těla, časovými limity a rate limitingem. Compose vystavuje port jen na loopback. Klíč načítejte ze správce tajemství. Neměňte původ obrazů a checkpointů bez nové kontroly.

Výchozí je jeden worker, MAX_INFLIGHT=1, CPU_THREADS=2, MEM_LIMIT=4g a dočasný tmpfs. ORT session se načte při prvním použití nebo /ready a zůstane v procesu. Kvantizaci zatím nepoužíváme, dopad na chybu hladiny na reálných datech nebyl ověřen. Po změně modelů restartujte worker.

Další postup popisuje [trénovací příručka](training/README.md).
