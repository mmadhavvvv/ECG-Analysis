FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Expose the port
EXPOSE 7860

# Command to run the app
# Use uvicorn to serve the FastAPI app
CMD ["uvicorn", "web.backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
