FROM python:3.12-slim

WORKDIR /app

# Install dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY src/ ./src/
COPY run_baseline.py .

# Data and reports directories
RUN mkdir -p data/raw reports

# Default: run baseline pipeline and generate plots
CMD ["python", "run_baseline.py", "--regenerate", "--plot"]
