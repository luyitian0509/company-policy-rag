"""入库脚本：复用仓库的父子块切分与 bge-m3 向量，写入 milvus-lite 本地文件库。

不修改仓库任何文件：仅通过 sys.path 引用 rag_qa / base 模块。
与仓库 VectorStore 的差异：
  - MilvusClient 用本地 .db 文件（milvus-lite）而不是 http://127.0.0.1:19530
  - dense 字段固定用 FLOAT_VECTOR(fp32)，索引类型用 FLAT（milvus-lite 不支持 IVF_FLAT）
  - 不使用 database_name（lite 只有 default 库）
"""
import os
import sys
import json
import time
import hashlib

RUN_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = str(__import__('pathlib').Path(__file__).resolve().parents[3])
sys.path.insert(0, REPO)

from pymilvus import MilvusClient, DataType                      # noqa: E402
from milvus_model.hybrid import BGEM3EmbeddingFunction           # noqa: E402
from base import Config                                          # noqa: E402
from rag_qa.core.process_documents import process_documents      # noqa: E402

DB_PATH = os.path.join(RUN_DIR, 'milvus_lite.db')
COLLECTION = Config.MILVUS_COLLECTION   # policy_rag
BATCH = 32


def main():
    t0 = time.time()
    print(f'[1/4] 切分文档: {Config.DATA_DIR}')
    chunks = process_documents(
        directory_path=Config.DATA_DIR,
        parent_chunk_size=Config.PARENT_CHUNK_SIZE,
        child_chunk_size=Config.CHILD_CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP,
    )
    print(f'      子块数量 = {len(chunks)}，父块数量 = '
          f'{len({c.metadata["parent_id"] for c in chunks})}')

    print('[2/4] 加载 bge-m3 嵌入模型')
    device = 'cuda' if _cuda() else 'cpu'
    print(f'      device = {device}')
    ef = BGEM3EmbeddingFunction(Config.EMBEDDING_MODEL_PATH, device=device,
                                use_fp16=(device == 'cuda'))
    dense_dim = ef.dim['dense']
    print(f'      dense_dim = {dense_dim}')

    print('[3/4] 建库 / 建集合')
    client = MilvusClient(uri=DB_PATH)
    if client.has_collection(COLLECTION):
        client.drop_collection(COLLECTION)
        print(f'      已删除旧集合 {COLLECTION}')
    schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field('id', DataType.VARCHAR, max_length=100, is_primary=True)
    schema.add_field('text', DataType.VARCHAR, max_length=65535)
    schema.add_field('dense_vector', DataType.FLOAT_VECTOR, dim=dense_dim)
    schema.add_field('sparse_vector', DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field('parent_id', DataType.VARCHAR, max_length=100)
    schema.add_field('parent_content', DataType.VARCHAR, max_length=65535)
    schema.add_field('source', DataType.VARCHAR, max_length=50)
    schema.add_field('timestamp', DataType.VARCHAR, max_length=50)

    ip = client.prepare_index_params()
    ip.add_index(field_name='dense_vector', index_name='dense_index',
                 index_type='FLAT', metric_type='IP')
    ip.add_index(field_name='sparse_vector', index_name='sparse_index',
                 index_type='SPARSE_INVERTED_INDEX', metric_type='IP',
                 params={'drop_ratio_build': 0.2})
    client.create_collection(collection_name=COLLECTION, schema=schema,
                             index_params=ip)
    client.load_collection(COLLECTION)

    print('[4/4] 向量化并入库')
    total = 0
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start:start + BATCH]
        texts = [d.page_content for d in batch]
        emb = ef(texts)
        rows = []
        for i, doc in enumerate(batch):
            row = emb['sparse'][i].tocsr()
            rows.append({
                'id': hashlib.md5(doc.page_content.encode('utf-8')).hexdigest(),
                'text': doc.page_content,
                'dense_vector': [float(x) for x in emb['dense'][i]],
                'sparse_vector': {int(k): float(v) for k, v in zip(row.indices, row.data)},
                'parent_id': doc.metadata['parent_id'],
                'parent_content': doc.metadata['parent_content'],
                'source': doc.metadata.get('source', 'unknown'),
                'timestamp': doc.metadata.get('timestamp', 'unknown'),
            })
        client.upsert(COLLECTION, rows)
        total += len(rows)
        print(f'      已入库 {total}/{len(chunks)}')

    client.load_collection(COLLECTION)
    stats = client.get_collection_stats(COLLECTION)
    print(f'集合统计: {stats}')

    meta = {
        'collection': COLLECTION,
        'db_path': DB_PATH,
        'child_chunks': len(chunks),
        'parent_chunks': len({c.metadata['parent_id'] for c in chunks}),
        'dense_dim': dense_dim,
        'parent_chunk_size': Config.PARENT_CHUNK_SIZE,
        'child_chunk_size': Config.CHILD_CHUNK_SIZE,
        'chunk_overlap': Config.CHUNK_OVERLAP,
        'per_source': {},
        'elapsed_sec': round(time.time() - t0, 1),
    }
    for c in chunks:
        src = c.metadata.get('source', 'unknown')
        meta['per_source'][src] = meta['per_source'].get(src, 0) + 1
    with open(os.path.join(RUN_DIR, 'ingest_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print('入库完成:', json.dumps(meta, ensure_ascii=False))


def _cuda():
    import torch
    return torch.cuda.is_available()


if __name__ == '__main__':
    main()
