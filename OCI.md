# Ověřovací provoz na Oracle Cloud

Cílový stroj je VM.Standard.A1.Flex, 2 OCPU, 12 GB RAM, Canonical Ubuntu 24.04 ARM64. Použijte privátní podsíť s odchozím HTTPS, spravované SSH a šifrovaný disk. Přístup k API ponechte na loopbacku. Pro web používejte serverovou proxy s TLS, ověřením uživatele, limitem přenosu a lhůtou pro příjem těla. Klíč nepatří do prohlížeče. Zprovoznění kontejneru samo o sobě nedokládá přesnost.

## Instalace

Na čistém Ubuntu s povoleným Universe lze použít distribuční balíčky. Používáte-li už Docker CE, ponechte jeho compose-plugin. Příkazy docker spouští oprávněný správce, přístup k socketu odpovídá právům správce stroje.

```bash
uname -m
sudo apt-get update
sudo apt-get install -y git curl docker.io docker-compose-v2 python3-venv tesseract-ocr-eng tesseract-ocr
sudo systemctl enable --now docker
docker compose version
git clone https://github.com/domisskoo/FillmetryAI.git
cd FillmetryAI
git rev-parse HEAD
mkdir -p models/registry runs data
export MODEL_STORE="$PWD/models/registry"
read -rsp 'API key from Vault: ' API_KEY
export API_KEY
bash scripts/oci.sh deploy
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/ready
curl -fsS -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/v1/model-info
docker compose ps
docker stats --no-stream
```

Vygenerujte náhodný klíč alespoň 32 bajtů a uložte jej do OCI Vault. V každém novém shellu obnovte API_KEY a MODEL_STORE. Dokumentace předpokládá přihlášení ke GitHubu pro soukromé repo. Pro opakované nasazení používejte zkontrolovaný commit. Sestavení stáhne NanoDet s kontrolou SHA‑256. Inference dále síť nepotřebuje. Skript před výměnou spustí kontrolu readiness v odděleném kontejneru a po výměně čeká na healthcheck. Restart krátce přeruší službu a zneplatní podpisy profilů.

Compose ve výchozím stavu vyžaduje ruční kontrolu všech odhadů (REQUIRE_REVIEW=1, ověřte require_review v model-info). Ponechte ji zapnutou do nezávislé validace. Při REQUIRE_REVIEW=0 se uplatní vlastní rozhodnutí algoritmu. Compose nastavuje CPU_THREADS=2, MAX_INFLIGHT=1, MEM_LIMIT=4g, REQUEST_TIMEOUT=30 a RATE_PER_MINUTE=60 pro všechny POST dohromady v jednom procesu. Timeout vrátí 504, rozběhnutou nativní operaci nemusí zastavit. Při zaseknutí restartujte službu. Snímky procházejí pamětí a tmpfs. Odpovědi s diagnostikou obsahují fotografii. Nelogujte tělo ani hlavičky. Kontrolujte 429, 5xx, RSS a čas zpracování. Na stejném stroji nespouštějte současně trénování a měření latence.

## Oddělené prostředí pro správu a trénování

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-cpu.txt -e '.[test]'
python -m bottle_volume.models
python -m pytest -q
# Volitelný CPU trénink
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -c constraints-cpu.txt -e '.[train,test]'
python -m training.synthetic data --start 100 --count 96 > data/dev.jsonl
bash scripts/train-arm.sh data/dev.jsonl runs/a1 --epochs 8 --freeze 1
```

Na externím NVIDIA stroji s kompatibilním ovladačem místo CPU indexu použijte například https://download.pytorch.org/whl/cu126 pro stejnou dvojici verzí. Ověřte dostupnost GPU přes `python -c 'import torch; assert torch.cuda.is_available()'`. Poté spusťte [fine-tuning](training/README.md) v samostatném adresáři runs/v2. Po ověření PyTorch proti ORT přeneste výstupy do pracovního adresáře mimo registr.

```bash
# Z trénovacího stroje do existujícího adresáře runs na A1
scp runs/v2/v2.onnx runs/v2/v2.exposure.json ubuntu@a1:FillmetryAI/runs/
sha256sum runs/v2/v2.onnx
```

## Porovnání, aktivace a návrat

Použijte jen důvěryhodné soubory. Ověřte SHA proti zdrojovému stroji nezávislým kanálem. Všechny rodiny lahví z holdoutu musejí být odloženy před učením. Doplňte skutečně naměřené ml, kapacitu a viditelnost. Simulace neprojdou kontrolou. Přepínač --split all pro aktivaci nepoužívejte.

```bash
source .venv/bin/activate
unset SEG_MODEL SEG_SHA256 ENV
if test -e "$MODEL_STORE/current.onnx"; then
  export SEG_MODEL="$MODEL_STORE/current.onnx"
  export SEG_SHA256="$(sha256sum "$SEG_MODEL" | cut -d' ' -f1)"
fi
python -m training.evaluate data/measured.jsonl --masks > runs/old.json
unset SEG_MODEL SEG_SHA256
digest=$(sha256sum runs/v2.onnx | cut -d' ' -f1)
SEG_MODEL=runs/v2.onnx SEG_SHA256="$digest" python -m training.evaluate data/measured.jsonl --masks > runs/new.json
python -m training.registry "$MODEL_STORE" runs/v2.onnx runs/old.json runs/new.json
bash scripts/oci.sh restart
```

Registr vyžaduje párové výsledky na reálném testu, MAE přijatých pod 20 ml, přes 90 % přijatých mezi viditelnými, kontrolu regresí, historie dat a pytest. Samostatně zkontrolujte licence, počty, chybné akceptace a nejhorší případy. Správce ručí za původ reportů, dat a historie. Zápis do registru povolte jen správci. Kontejner UID 65532 potřebuje čtení souborů a průchod adresářem. Připojuje se pouze registr pro čtení. Aktivace používá neměnné jméno podle SHA, JSON se záznamem schválení a atomickou výměnu odkazu current.onnx. Po každé změně znovu ověřte model-info a ukázkový POST dle README.

- `bash scripts/oci.sh rollback` obnoví předchozí vlastní model, pokud je uložen previous.onnx. Vyžaduje aktivní Python prostředí s knihovnou.
- `bash scripts/oci.sh nano` spustí základní model pro tuto výměnu. Pro trvalý návrat použijte nový prázdný MODEL_STORE, archivujte původní registr a ponechte SEG_MODEL a SEG_SHA256 nenastavené. Další deploy či restart jinak znovu vybere current.onnx.
- Pro návrat celé aplikace sestavte předchozí ověřený commit v samostatném pracovním adresáři se stejným názvem Compose projektu a odpovídajícím registrem.

Před výměnou zazálohujte registr včetně relativních symlinků, reporty, trénovací adresáře a povolené verze datasetu. Například v době bez zápisů spusťte `tar -czf /mnt/backup/fillmetry-$(date +%F-%H%M%S).tgz models/registry runs data` pro výchozí cesty na šifrované úložiště. Omezte práva a dobu retence podle souhlasu. Pravidelně ověřte obnovu do nového adresáře, kontrolní součty a /ready před přepnutím. Archiv nepatří do Gitu ani obrazu.

Výkon A1 změřte na samostatném stroji podle [benchmarku](benchmarks/README.md) a zvlášť přes HTTPS včetně uploadu. Nativní ARM64 CI nepokrývá OCI síť ani výkon konkrétního Ampere.
