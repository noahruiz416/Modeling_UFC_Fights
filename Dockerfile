FROM python:3.13-slim
WORKDIR /srv
COPY . .
RUN pip install --no-cache-dir -e .
EXPOSE 8000
CMD ["python", "-m", "ufcdata", "serve", "--host", "0.0.0.0", "--update-hours", "24"]
