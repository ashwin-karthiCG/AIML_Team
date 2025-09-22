# Use a stable Debian-based Python image for better package support
FROM python:3.11-bullseye

# Set working directory inside container
WORKDIR /app

# Update package lists and install required system packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1-mesa-glx \
    libomp-dev \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file and install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip setuptools wheel
RUN pip install --no-cache-dir -r requirements.txt

# Copy the backend source code into the container
COPY app ./app

# Expose port for the FastAPI application
EXPOSE 8000

# Command to run the app using Uvicorn with reload enabled for development
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"]
