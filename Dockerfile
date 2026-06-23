FROM python:3.11-slim

# System deps needed by some Python wheels (sentence-transformers / FlagEmbedding)
# and the healthcheck curl in docker-compose.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first to leverage Docker layer caching.
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

# Install the package itself (editable) so `financial_rag` is importable everywhere.
COPY . .
RUN pip install --no-cache-dir -e .

EXPOSE 8501

# Default command is overridden by docker-compose; kept here so `docker run` works too.
CMD ["streamlit", "run", "financial_rag/ui/streamlit_app.py", "--server.address=0.0.0.0"]
