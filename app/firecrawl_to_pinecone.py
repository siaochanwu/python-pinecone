import os
import time
from typing import Generator
from firecrawl import Firecrawl
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

# --- 常數設定 ---
INDEX_NAME = "firecrawl-web-index"
DIMENSION = 768
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
BATCH_SIZE = 100
BASE_URL="https://www.typescriptlang.org/docs/"


# --- 初始化 ---
def init_pinecone(api_key: str) -> Pinecone:
    pc = Pinecone(api_key=api_key)
    if INDEX_NAME not in pc.list_indexes().names():
        print(f"正在建立新索引 '{INDEX_NAME}'...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric='cosine',
            spec=ServerlessSpec(
                cloud='aws',
                region='us-east-1'
            )
        )

        while not pc.describe_index(INDEX_NAME).status["ready"]:
            time.sleep(1)
    
    return pc

# --- 爬取所有 TypeScript 文件 ---
def crawl_docs(firecrawl: Firecrawl, url: str) -> list[dict]:
    """
    用 crawl() 遞迴爬取整個網站，回傳每頁的 markdown 與來源 URL。
    crawl_url 會自動跟隨同網域的連結，直到沒有新頁面為止。
    """
    print(f"開始爬取: {url}")
    # print(dir(firecrawl)) 
    result = firecrawl.crawl(
        url,
        limit=500,
        include_paths=["/docs/*"],
        exclude_paths=["/blog/*"],
        scrape_options={"formats": ["markdown"]},
    )
    pages = result.data
    print(f"共爬取 {len(pages)} 頁。")
    return pages

# --- 單頁爬取 ---
def scrape_page(firecrawl: Firecrawl, url: str) -> list[dict]:
    print(f"正在爬取：{url}")
    result = firecrawl.scrape(url, formats=["markdown"])
    markdown = getattr(result, "markdown", "") or ""
    source   = url

    if not markdown.strip():
        print("警告：取得的內容為空")
        return []

    return [{"markdown": markdown, "metadata": {"sourceURL": source}}]

# --- 切割 ---    
def chunk_pages(pages: list) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ".", " "],
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = []
    for page in pages:
        markdown = getattr(page, "markdown", "") or ""
        source   = getattr(page.metadata, "source_url", "") if page.metadata else "unknown"


        if not markdown.strip():
            continue
        for text in splitter.split_text(markdown):
            chunks.append({"text": text, "source": source})
    print(f"切割成 {len(chunks)} 個區塊")
    return chunks
        
# --- 批次產生向量並上傳 ---
def batched(lst: list, size: int) -> Generator:
    for i in range(0, len(lst), size):
        yield lst[i : i + size]

def upsert_chunks(index, model: SentenceTransformer, chunks: list[dict]):
    for batch_idx, batch in enumerate(
        tqdm(list(batched(chunks, BATCH_SIZE)), desc="Upserting to Pinecone")
    ):
        texts = [c["text"] for c in batch]
        vectors = model.encode(texts, show_progress_bar=False)
        records = [
            {
                "id": f"chunk-{batch_idx * BATCH_SIZE + i}",
                "values": vec.tolist(),
                "metadata": { "text": text, "source": chunk["source"] }
            }
            for i, (text, vec, chunk) in enumerate(zip(texts, vectors, batch))
        ]
        index.upsert(vectors=records)
        
# --- 主流程 ---
def main():
    firecrawl_key = os.getenv("FIRECRAWL_API_KEY")
    pinecone_key = os.getenv("PINECONE_API_KEY")

    if not firecrawl_key or not pinecone_key:
        raise EnvironmentError("請先設定 FIRECRAWL_API_KEY 與 PINECONE_API_KEY") 

    pc = init_pinecone(pinecone_key)
    index = pc.Index(INDEX_NAME)
    model = SentenceTransformer('shibing624/text2vec-base-chinese')
    firecrawl = Firecrawl(api_key=firecrawl_key)
    
    # pages = crawl_docs(firecrawl, BASE_URL)
    pages = scrape_page(firecrawl, "https://www.typescriptlang.org/docs/handbook/2/everyday-types.html")
    chunks = chunk_pages(pages)
    upsert_chunks(index, model, chunks)

    print("✅ 所有向量已上傳至 Pinecone。")

if __name__ == "__main__":
    main()
