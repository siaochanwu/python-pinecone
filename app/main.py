from sentence_transformers import SentenceTransformer
from pinecone import Pinecone, ServerlessSpec
import os
import time

print("正在載入模型...")
# 改用專門針對中文訓練的語意模型 (更適合中文，但維度改為 768)
model = SentenceTransformer('shibing624/text2vec-base-chinese')

# sentences = ["這是第一句話", "這是第二句話"]
# embeddings = model.encode(sentences)
# print(f"向量維度: {embeddings.shape}")

# api_key = os.getenv("PINECONE_API_KEY")
# pc = Pinecone(api_key=api_key)
# print("Pinecone 連結成功")

documents = [
    {"id": "p1", "text": "如何製作天然酵母酸種麵包"},
    {"id": "p2", "text": "Node.js 非同步程式設計指南"},
    {"id": "p3", "text": "法式長棍麵包的發酵技巧"},
    {"id": "p4", "text": "Python 機器學習入門教學"}
]

# 將文字轉化為向量 (Vectorization)
# text2vec-base-chinese 輸出的維度是 768
sentences = [doc["text"] for doc in documents]
vectors = model.encode(sentences)

# 初始化 Pinecone 並建立索引
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index_name = "example-index-zh"

# 如果索引不存在則建立 (維度必須與模型輸出的 768 一致)
if index_name not in pc.list_indexes().names():
    print(f"正在建立新索引 '{index_name}'...")
    pc.create_index(
        name=index_name,
        dimension=768,
        metric='cosine',
        spec=ServerlessSpec(
            cloud='aws',
            region='us-east-1'
        )
    )

index = pc.Index(index_name)

# 將向量上傳 (Upsert)
print("正在上傳向量資料到 Pinecone...")
records = []
for doc, vec in zip(documents, vectors):
    records.append({"id": doc["id"], "values": vec.tolist(), "metadata": {"text": doc["text"]}})

index.upsert(vectors=records)

# Pinecone 的資料上傳是非同步的 (Eventual Consistency)
# 剛上傳完馬上搜尋可能搜不到最新資料，所以加上稍微的等待時間
print("資料已上傳，等待 5 秒讓向量庫建立索引...")
time.sleep(5)

# 進行語意搜尋 (Semantic Search)
query = "我想學做麵包"
query_vector = model.encode(query).tolist()

results = index.query(vector=query_vector, top_k=2, include_metadata=True)

print(f"查詢語句：{query}")
for match in results['matches']:
    print(f"結果: {match['metadata']['text']} (相似度分數: {match['score']:.4f})")