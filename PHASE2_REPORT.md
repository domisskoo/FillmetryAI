# FillmetryAI 0.2 · výsledky auditu a ověření

**Rozhodnutí pro provoz s inventurními daty: vyžadovat kontrolu člověkem.** Výchozí systém má lepší výsledky na jednoduché simulaci. Scény s realistickými odrazy odhalily zásadní problémy s přenosem na jiný typ snímků. Nezávislé fotografie neznámých lahví s ověřeným objemem nebyly k dispozici. Cíle MAE pod 20 ml, pod 10 ml v kontrolovaných podmínkách a přes 90 % přijetí u měřitelných fotografií zůstávají na reálných datech neprokázané.

[Reprodukce a definice metrik](benchmarks/README.md) · [Data včetně skupin a chyb](benchmarks/phase2.json) · [Modely a licence](RESEARCH.md) · [Trénink](training/README.md) · [Postup pro OCI](OCI.md)

## Měření před a po opravách

Porovnání d5a5e0c a 2f273f3 používá stejné manifesty, známou nominální kapacitu, jednu fotografii a AUTO. Všechny řádky jsou simulace. MAE v prvním páru sloupců zahrnuje jen automaticky přijaté výsledky. Další dva sloupce zahrnují i číselné odhady k ověření. Chybné přijetí znamená chybu přes 20 ml nebo přijetí při neviditelné referenční hladině.

| Sada a verze | Přijato | MAE ml | Číselné | MAE ml | Bez čísla | Chybně přijato |
|---|---:|---:|---:|---:|---:|---:|
| sim1 0–23 původní | 4/24 (16,7 %) | 10,42 | 6 | 8,75 | 18 | stará metrika chybí |
| sim1 0–23 nová | 19/24 (79,2 %) | 4,15 | 19 | 4,15 | 5 | 1/19 |
| sim1 5000–5119 původní | 21/120 | 31,36 | 32 | 26,23 | 88 | — |
| sim1 5000–5119 nová | 75/120 | 5,14 | 78 | 5,70 | 42 | 2/75 |
| sim1 8000–8159 původní | 28/160 | 44,65 | 41 | 47,93 | 119 | — |
| sim1 8000–8159 nová | 101/160 (63,1 %) | 5,09 | 109 | 5,24 | 51 | 5/101 |

Na 24 scénách žádal systém čtyřikrát kontrolu a jednou měření odmítl. Hranatá láhev s indexem 17 dostala o 33,1 ml více. Na 160 scénách našel profil u 158, 45 snímků poslal ke kontrole (8 s číslem) a 14 odmítl. Ze 120 viditelných hladin automaticky přijal 101 (84,2 %). Pět chyb představuje 3,13 % všech vstupů a 4,95 % přijatých. Všech pět podhodnocovalo o 20,3 až 33,7 ml. U přijatých činily RMSE 8,28 ml, medián absolutní chyby 2,65 ml, P90 12,39 ml, P95 18,81 ml a bias −2,72 ml. Do 10/20/30 ml se vešlo 82,2/95,0/99,0 %. IoU lahve 0,968 a odvozené náplně 0,811 zahrnují i selhání. Průměrná chyba viditelné hladiny s odhadem byla 0,38 % výšky. U 109 číselných odhadů měla lineární výška MAE 102,15 ml. Interval pokryl jen 76,1 % hodnot. **Interval je nekalibrovaný.**

Sada 24 je vývojová. Na 120 snímcích jsme objevili záměnu hran etikety za hladinu, včetně chyby přes 700 ml. Před ochranou proti etiketám bylo přijato 81/120 s MAE 23,36 ml. Na sadě 160 jsme před poslední kontrolou konfliktů přijali 107/160 s MAE 4,86 ml. Zpřísnění kvůli odleskům odebralo šest dobrých výsledků a zachovalo pět chybných. Jde o vývojová srovnání po opakovaném měření. Sady nepředstavují nezávislé provozní ověření.

## Zátěžový test s refrakcí

Blender 4.3.2 Cycles, CPU, 24 vzorků na pixel. Procedurální pozadí, nepravidelné sklo, světla, meniskus, etikety a dutina s proměnnou tloušťkou. Objem pochází z meshe kapaliny. Anotace jsou projekce bez optického lomu. Za viditelnost považují geometrickou nezakrytost. V praxi může hladina splynout s pozadím.

- Bar 256 px, seedy 0–11. NanoDet odmítl 12/12 kvůli více lahvím. SAM2 Small v experimentu před poslední kontrolou přijal 3/12 chybně, MAE 454,24 ml.
- Jedna láhev 256 px, stejné designy. Před opravou prošly 4/12 s MAE 169,97 ml. Tři chybná přijetí zahrnovala prázdnou láhev a podhodnocení o 566,6 ml. Po opravě 1/12, sedm kontrol a čtyři odmítnutí. Jediný odhad se lišil o 7,08 ml, ale hladina o 11,5 % výšky. Tak malý vzorek nedokládá spolehlivost.
- Nové samostatné scény 384 px, seedy 100–111, vygenerované po úpravě pravidla. Jedna automatická odpověď, pět kontrol a šest odmítnutí. **Jediná automatická odpověď byla chybná o 554,49 ml.** U nepravidelné hnědé lahve 107 se barva, hrana i lokální minimum shodly poblíž hrdla na 13,5 % výšky místo anotovaných 70,9 %. I při IoU lahve 0,885 vyšlo 864,5 ml místo 310,0 ml. Na tento případ jsme nedolaďovali prahy.

Proto výchozí Compose vynucuje lidskou kontrolu, i když původní algoritmus vrátí success. Metriky měří samostatný engine před provozním pravidlem. Rozhodnutí lze změnit pouze konfigurací serveru. Před nasazením bez kontroly je potřeba nezávislé ověření včetně tmavého skla a téměř plných lahví.

## Audit a změny

| Zjištění | Oprava a kontrola |
|---|---|
| AUTO zahazoval výsledek FAST při selhání ACCURATE | Zachování kandidátů, porovnání šířky intervalu, podpory rozhraní, neshody a rizika. Rozdíl přes 4 % výšky či 5 procentních bodů naplnění vyžaduje kontrolu. Diagnostika se vykreslí až po rozhodnutí. Test selhání druhého průchodu a rozporu. |
| Box z COCO nestačí na průhledný obrys | Kontrola jediné uzavřené siluety s hrdlem na čistém pozadí, GrabCut v ROI, kontrola překryvu boxu a počtu objektů. Při chybějícím boxu je pro automatické měření potřeba důkaz menisku. |
| Hrany etiket, dna, odlesky a přenos masky přes okraj | Lokální kontrast vůči oběma stranám menisku, adaptivní Canny, barevné a texturní změny, Hough, RANSAC a kontrola konkurujících hran. Nulování okrajů diference masky. Testy etikety a konfliktního odlesku. Korelované chyby všech metod přetrvávají. |
| Pevná stěna, dno, hladina plnění a nekontrolovaný druhý pohled | Symetrické hrany, volitelná vnitřní maska, odhad dna a hrdla, proměnný průřez, kontrola osy, ramen a identity snímků. Testy přijímají konzistentní různé pohledy a odmítají kopii. Neověří skutečný úhel 90° ani identitu výrobku. |
| Příliš úzké vyjádření rizika | Monte Carlo po dávkách přenáší nejistotu hladiny, dna, tloušťky, hloubky, průřezu, perspektivy, OCR a původního naplnění. OOD je heuristika siluety. Uživatelská kapacita je považována za danou. Monokulární hloubka zůstala diagnostická. |
| Procenta se tvářila jako úspěch v ml, přepočet důvěřoval klientovi | Pět stavů, provenience, validace vrstev a kapacity, podpis serveru nad profilem, ruční korekce vždy ke kontrole v API. Test změny obsahu, mezních hodnot a chybějícího podpisu. |
| Riziko přetížení nebo nechráněného API | Povinný klíč mimo explicitní lokální režim, limit deklarovaných i skutečných bajtů a pixelů, rate limit, omezení paralelismu i po timeoutu, chyby bez vracení vstupů, dočasné úložiště, ošetření OpenCV, OCR a ONNX. Nastavení jednotlivých procesů vyžaduje vnější ochranu při horizontálním škálování. |
| Vlastní model v kontejneru neměl bezpečný postup výměny | Trvalý read-only mount, SHA‑256, limit velikosti, kontrola typu a tvaru tensorů, zkušební inference a kontrola konečnosti. Ověření registru, verze, rollback a testy chybějících i poškozených souborů. Správce registru je důvěryhodný. |
| Resume neumožňoval přechod na jiný dataset | Samostatný --init-checkpoint, nový optimizer a historie rodičů. Resume kontroluje obsah dat. Test trénuje dvě verze, pokračuje v tréninku, ověřuje rodiče, export, výměnu i návrat. |
| Riziko úniku dat a chybné aktivace | Rozdělení podle rodiny, kontrola ID a SHA snímků, historie expozice, párové porovnání totožných reálných vstupů a testy před aktivací. Staré checkpointy bez historie jsou výzkumné. Vyžaduje ruční kontrolu podobných designů a externích dat. |
| Chybějící rozlišení jmenovatelů a problém regrese při testu NumPy pole | Samostatné číselné a automatické metriky, viditelnost, falešná přijetí, skupiny, intervaly a kontrola prázdného pole podle délky. Výsledky regrese podléhají stejnému výběru snímků. |

## Modely, trénink a výkon

Linux x86‑64, Python 3.12, dvě CPU, jeden proces na měření. Sada 24, včetně diagnostiky. Časy zahrnují studený start ORT u prvního snímku. SAM byl načten před časováním. Izolovaná měření NanoDet zahrnují odloženou vizualizaci, vlastní ONNX byly měřeny před touto změnou. Časy kolísají podle zatížení. Chybí samostatná ablace každé optimalizace a měření na OCI.

| Varianta | Přijato z 24 | MAE přijatých ml | P50/P95 ms | Peak RSS MiB |
|---|---:|---:|---:|---:|
| NanoDet FAST | 13 | 4,74 | 50/69 | 202 |
| NanoDet AUTO | 19 | 4,15 | 71/128 | 203 |
| NanoDet ACCURATE | 19 | 4,15 | 78/157 | 202 |
| MobileNet surface2 AUTO | 19 | 4,56 | 58/119 | 199 |
| MobileNet distilled AUTO | 19 | 4,61 | 43/107 | 199 |
| MobileNet INT8 AUTO | 8 | 28,83 | 46/122 | 197 |
| SAM2 Small FAST před kontrolou odlesků | 18 | 4,87 | 5779/7048 | 1238 |

- **NanoDet Plus 2022nov** z OpenCV Zoo (Apache 2.0) zůstává jediným výchozím detektorem. Lokalizuje COCO bottle. Hladinu odhaduje další obrazové zpracování. OCR používá Tesseract (Apache 2.0). ORT je MIT, NumPy a SciPy BSD, OpenCV Apache 2.0, FastAPI MIT. Produkční image neobsahuje PyTorch ani CUDA.
- **SAM2 Vessel Fill Level Small** z oficiálního Drive byl načten s ověřeným SHA a striktní shodou parametrů. Modely dle README Apache 2.0. Poskytuje vessel, filled a transparent. Filled může zahrnovat pevné materiály. Samostatnou anotaci menisku, stěn ani ml neposkytuje. Použili jsme jej v experimentálním adaptéru a pro distilaci. Nebyl nasazen. Přesné hashe jsou v JSON a instalačních skriptech.
- **MobileNetV3 Small** z torchvision (BSD, podmínky ImageNet posoudit zvlášť) s vlastní hlavou má jedenáct maskových výstupů. Pilot na 96 scénách, následně 12 epoch surface2 nad manifestem 320 scén (220 trénink, 67 validace, 33 odloženo). Kombinace Dice, focal a BCE s váhou 3 pro tenkou hladinu. Poslední validační IoU lahve 0,960, kapaliny 0,589 a hladiny jen 0,191. Nelze doložit přínos jednotlivých složek loss. Maximální odchylka PyTorch proti ORT pro surface2 přibližně 0,000088. Zkouška distilace použila sedm trénovacích snímků z výřezu dvanácti a jednu epochu. Odchylka 0,000084. Žádné prokázané zlepšení objemu. INT8 po kalibraci zhoršil detekci, šest z osmi přijetí chybných. Tyto váhy se nešíří ani neaktivují.
- **Regrese**. Původní MLP zhoršila MAE z 8,75 na 25,76 ml. Malý a selektivní vzorek a učení podílu bez detailu profilu jsou pravděpodobné příčiny. MLP po novém trénování na příznacích před poslední kontrolou dosáhla při vyhodnocení na nových 109 odhadech MAE 9,38 ml. Ridge přidává deset šířek profilu, dno, tloušťku, perspektivu a další parametry. Učí reziduum v ml. Na 145 trénovacích a 45 validačních příkladech vyšla penalizace 100. Na 109 odhadech klesla MAE z 5,24 na 4,73 ml, medián se zhoršil z 2,66 na 3,23 ml. Obě korekce vypnuté.
- **Importy a zamítnuté varianty**. Test oficiálních ukázek ověřil LabPics (113 012 pixelů nádoby a 24 410 kapaliny) a TransProteus (104 144 pixelů nádoby a neprázdnou hloubku). Bez tréninku na ukázkách nebo odvozování ml z masek. LiquidMonitorAI nepoužit vzhledem k nevyřešenému proprietárnímu použití Ultralytics AGPL/Enterprise. Zenodo s XYZ modelem vrátilo 403, DVC LabLiquidVision vyžadovalo OAuth. Ostatní zdroje, kód, podmínky vah a datasetů rozebírá [licenční přehled](RESEARCH.md). Úplné archivy ani práva k veškerým předtrénovacím datům nebyly ověřeny.

## Ověření a navazující práce

Lokálně 45 testů prošlo včetně ONNX, API, povinné kontroly, analytické geometrie, dvou pohledů, tréninku, obnovení, nového datasetu, historie a rollbacku. Sedm upozornění se týká budoucích změn TestClient a exportéru TorchScript. Ruff a validace Compose prošly. [Nativní CI na x86‑64 a ARM64 a trénink](https://github.com/domisskoo/FillmetryAI/actions/runs/51136128962) ověřily výpočetní verzi 2f273f3 včetně Docker smoke testu s autentizací a analýzou simulovaného PNG. Následující změna doplnila povinnou kontrolu v Compose a odložené vykreslení. [Aktuální běhy CI](https://github.com/domisskoo/FillmetryAI/actions). Nebyl proveden běh na konkrétní VM v OCI ani na NVIDIA GPU.

1. Získat fotografie celých fyzických lahví s ID rodiny, viditelností, maskami, nominální kapacitou a vážením po odečtu táry s převodem podle hustoty a teploty. Zahrnout prázdné a plné lahve, barevné sklo, tmavý bar, okluze i druhé pohledy. Vyhradit celé neviděné designy a zvláštní kalibrační sadu. Uchovat odmítnutí.
2. Podle [trénovací příručky](training/README.md) doplnit odborně anotované hranice hladin a negativní příklady odlesků, provést fine-tuning a srovnat lokalizaci s čistou geometrií. Oddělit hodnocení průřezu, OCR a měřítka. Kalibrovat intervaly mimo finální test.
3. Na A1 podle [návodu](OCI.md) změřit souběh, latenci, paměť a chybovost při známé i OCR kapacitě. Spustit párové porovnání a ručně vyhodnotit i nejhorší případy. Žádný nový checkpoint zatím nesplnil podmínky aktivace.
