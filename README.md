# Python Pinecone 語意搜尋專案

這是一個簡單的語意搜尋 (Semantic Search) 專案範例，使用 Python 結合 **Pinecone 向量資料庫** 與 **Hugging Face Sentence Transformers**，展示如何將中文語句轉換為向量，並儲存至 Pinecone 中進行相似度檢索。

## 專案特色

- **Docker 化開發環境**：透過 `docker-compose.yml` 統一開發環境，無需在本地機器安裝 Python 及相關套件。
- **優化中文支援**：採用 `shibing624/text2vec-base-chinese` 模型，大幅提升中文句子的向量化與檢索精準度。
- **模型快取持久化**：使用 Docker Volume 持久化 Hugging Face 下載的模型，加快容器重啟速度。

## 系統需求

- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- [Pinecone 帳號與 API Key](https://www.pinecone.io/)

## 專案結構

```
python-pinecone/
├── app/
│   └── main.py              # 主要執行腳本（包含上傳資料庫與搜尋功能）
├── .env                     # 環境變數設定檔（需自行建立）
├── docker-compose.yml       # Docker Compose 設定檔
├── Dockerfile               # Docker 映像檔構建指令
├── requirements.txt         # Python 依賴套件列表
└── README.md                # 專案說明文件
```

## 快速開始

### 1. 設定環境變數

在此專案根目錄下建立一個 `.env` 檔案，並將你的 Pinecone API Key 填入：

```env
PINECONE_API_KEY=your_pinecone_api_key_here
```

### 2. 構建並啟動 Docker 容器

由於預設是執行完單次任務即退出，最建議的執行方式是利用 `docker compose run` 來執行腳本。

首先，若有需要，你可以先建置專案（非必須，執行 run 時如果沒有 image 會自動 build）：
```bash
docker compose build
```

### 3. 執行語意搜尋範例

執行主程式 `app/main.py`：

```bash
docker compose run --rm app python app/main.py
```

`--rm` 參數可在程式執行完畢後自動清理臨時建立的容器，保持環境乾淨。

## 程式運作流程 (`app/main.py`)

1. **載入模型**：初始化 `text2vec-base-chinese` 語意模型。
2. **文字向量化**：將建立好的示範文件轉換為 768 維度的向量。
3. **建立 Pinecone 索引**：連線並檢查是否存在名為 `example-index-zh` 的索引，若無則自動在 AWS us-east-1 建立 Serverless 索引。
4. **上傳資料 (Upsert)**：將向量與原始文本（Metadata）上傳至 Pinecone。
5. **語意檢索**：等待索引建立完成後，輸入查詢字串（如：「我想學寫程式」），系統會比較向量的相似度 (Cosine Similarity)，並回傳最相關的結果。
