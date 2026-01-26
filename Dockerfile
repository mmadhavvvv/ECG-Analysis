FROM python:3.9-slim

# Set up a new user named "user" with user id 1000
RUN useradd -m -u 1000 user
ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /app

# Install system dependencies (must be done as root)
USER root
RUN apt-get update && apt-get install -y \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the files and change ownership to user
COPY . .
RUN chown -R user:user /app

# Switch to the non-root user
USER user

# Hugging Face Spaces port
EXPOSE 7860

# Run the app
CMD ["uvicorn", "web.backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
