FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
WORKDIR /srv
COPY requirements.lock .
RUN pip install --no-cache-dir --require-hashes -r requirements.lock
COPY . .
# The server writes only to the folders that compose.yaml keeps
RUN pip install --no-cache-dir --no-deps -e . \
    && useradd --system --uid 10001 ufc \
    && mkdir -p data ledger app \
    && chown -R ufc data ledger app
USER ufc
EXPOSE 8000
CMD ["python", "-m", "ufcdata", "serve", "--host", "0.0.0.0", "--update-hours", "24"]
