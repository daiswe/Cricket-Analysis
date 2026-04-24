# Updated to use Python 3.12.11
FROM python:3.12.11-slim

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    git \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install core packages
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    httpx \
    pydantic \
    opencv-python-headless \
    cryptography \
    "fiber @ git+https://github.com/rayonlabs/fiber.git@a41ab890708757140a3cf4aae8e5af57a8b03159"

# Copy local code
COPY scorevision/miner/private_track/ ./scorevision/miner/private_track/
COPY scorevision/utils/logging.py scorevision/utils/schemas.py ./scorevision/utils/

# Initialize packages
RUN touch scorevision/__init__.py \
    scorevision/miner/__init__.py \
    scorevision/utils/__init__.py

# Install secondary requirements
RUN pip install --no-cache-dir -r ./scorevision/miner/private_track/AS/requirements.txt

EXPOSE 8000

CMD ["uvicorn", "scorevision.miner.private_track.server:app", "--host", "0.0.0.0", "--port", "8000"]
