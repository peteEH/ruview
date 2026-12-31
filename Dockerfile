FROM python:3.12-slim

WORKDIR /app

COPY server/requirements.txt ./server/requirements.txt
RUN pip install --no-cache-dir -r server/requirements.txt

COPY server ./server
COPY web ./web
COPY README.md pyproject.toml ./

EXPOSE 8080 5005/udp

CMD ["python3", "server/run.py", "--mode", "sim", "--host", "0.0.0.0", "--port", "8080", "--udp-port", "5005"]
