# Base RAPIDS image aligns with NVIDIA Cloud stack
FROM nvcr.io/nvidia/rapidsai/rapidsai:23.10-cuda11.8-runtime-ubuntu22.04-py3.10

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY energy_grid.csv .

ENV PORT=8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
