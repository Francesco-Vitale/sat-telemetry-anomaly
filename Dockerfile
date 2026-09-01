FROM python:3.12-slim

WORKDIR /app

# Install dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY src/ ./src/
COPY tests/ ./tests/
COPY run_baseline.py run_ml_pipeline.py run_fleet_pipeline.py ./

# Data, model, and report directories
RUN mkdir -p data/raw data/fleet data/shift models reports/fleet

# Default: run the Week 4 hybrid fleet pipeline and generate plots.
# (Week 2/3 pipelines are still available — see docker-compose.yml.)
CMD ["python", "run_fleet_pipeline.py", "--plot"]
