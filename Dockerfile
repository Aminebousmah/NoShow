FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY app ./app
RUN uv sync --frozen --no-dev

EXPOSE 8000 8501
CMD ["uv", "run", "--no-dev", "uvicorn", "noshow.api:app", "--host", "0.0.0.0", "--port", "8000"]
