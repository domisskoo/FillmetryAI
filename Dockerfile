FROM python:3.12-slim
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CPU_THREADS=2 ENV=production MODEL_DIR=/app/models
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng ca-certificates && apt-get clean
COPY constraints-cpu.txt pyproject.toml THIRD_PARTY_NOTICES.md ./
COPY src src
RUN --mount=type=tmpfs,target=/tmp --mount=type=secret,id=ca if [ -f /run/secrets/ca ]; then export PIP_CERT=/run/secrets/ca SSL_CERT_FILE=/run/secrets/ca; fi; pip install --no-cache-dir --no-compile -c constraints-cpu.txt . && python -m bottle_volume.models
USER 65532:65532
EXPOSE 8000
CMD ["uvicorn","bottle_volume.api:app","--host","0.0.0.0","--port","8000","--workers","1","--timeout-keep-alive","5","--no-access-log"]
