FROM python:3.12-slim

WORKDIR /app

# 安裝基本系統工具（若未來需要處理圖片或特殊運算時會用到
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# 升級 pip 並安裝套件
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# 這裡預留模型快取路徑，避免每次啟動容器都重新下載 Hugging Face 模型
ENV TRANSFORMERS_CACHE=/app/.cache/huggingface

COPY . .

# 不 COPY 程式碼，因為會用 Compose 的 Volume 掛載
# 這樣本地改程式，容器內會即時生效
CMD ["python", "app/main.py"]