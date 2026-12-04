# Imagen del servicio de tasación (Parte II). Construir y ejecutar desde la raíz del repositorio:
#   docker build -t tasador-ames .
#   docker run -p 8000:8000 tasador-ames        -> http://localhost:8000
# Requiere que models/pii/ exista (se genera al ejecutar el notebook PII).
FROM python:3.12-slim
WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt --extra-index-url https://download.pytorch.org/whl/cpu
COPY src/ src/
COPY models/pii/ models/pii/
EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
