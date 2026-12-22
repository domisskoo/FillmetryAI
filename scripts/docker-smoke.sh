#!/usr/bin/env bash
set -euo pipefail
image=${1:-fillmetry:phase2}
key=$(python -c 'import secrets;print(secrets.token_hex(24))')
tmp=$(mktemp -d)
python -m training.synthetic "$tmp" --start 14 --count 1 > "$tmp/demo.jsonl"
container=$(docker run --rm --read-only --tmpfs /tmp:size=128m --cap-drop ALL --detach -e API_KEY="$key" "$image")
trap 'docker stop --time 2 "$container" >/dev/null' EXIT
docker exec -i "$container" python -c '
import urllib.request as u,time,os,json,sys
url="http://localhost:8000"
for i in range(45):
    try:
        assert json.load(u.urlopen(url+"/ready",timeout=3))["ready"]
        break
    except OSError:time.sleep(1)
else:raise RuntimeError("readiness timeout")
try:u.urlopen(url+"/v1/model-info")
except u.HTTPError as ex:assert ex.code==401
else:raise AssertionError("missing auth")
body=b"--demo\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"a.png\"\r\n\r\n"+sys.stdin.buffer.read()+b"\r\n--demo\r\nContent-Disposition: form-data; name=\"nominal_capacity_ml\"\r\n\r\n700\r\n--demo--\r\n"
req=u.Request(url+"/v1/analyze",body,{"X-API-Key":os.environ["API_KEY"],"Content-Type":"multipart/form-data; boundary=demo"})
r=json.load(u.urlopen(req,timeout=30))
assert r["status"]=="success" and 0<r["estimated_remaining_ml"]<700 and r["profile_signature"]
print(r["model_version"],r["estimated_remaining_ml"])
' < "$tmp/s0000014.png"
