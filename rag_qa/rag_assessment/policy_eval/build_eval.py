"""检索 + 生成：完全跑真实的系统链路（混合检索 → 父块回填 → bge-reranker 精排 → DeepSeek 生成）。

只读取仓库模块，不改仓库文件：
  - 切分/父子块：rag_qa.core.process_documents（入库时已用）
  - 提示词：rag_qa.core.prompts.RAGPrompts.rag_prompt()
  - 生成模型：rag_qa.core.llm_provider.get_llm()（DeepSeek，temperature=0.1，与线上一致）
  - 检索参数：Config.RETRIEVAL_K=6（混合检索每路 top-k，融合后 top-6 子块）
               Config.CANDIDATE_M=3（父块去重后 rerank 取 top-3 作为上下文）
向量库换成 milvus-lite 本地文件库（milvus_lite.db），检索逻辑照抄 VectorStore.hybrid_search_with_rerank。
"""
import os
import sys
import json
import time

RUN_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = str(__import__('pathlib').Path(__file__).resolve().parents[3])
sys.path.insert(0, REPO)

from pymilvus import MilvusClient, AnnSearchRequest, WeightedRanker   # noqa: E402
from milvus_model.hybrid import BGEM3EmbeddingFunction                # noqa: E402
from sentence_transformers import CrossEncoder                        # noqa: E402
from base import Config                                               # noqa: E402
from rag_qa.core.prompts import RAGPrompts                            # noqa: E402
from rag_qa.core.llm_provider import get_llm                          # noqa: E402

DB_PATH = os.path.join(RUN_DIR, 'milvus_lite.db')
COLLECTION = Config.MILVUS_COLLECTION
TOPK = Config.RETRIEVAL_K        # 6
TOPM = Config.CANDIDATE_M        # 3


def retrieve(client, ef, reranker, query, source_filter=None):
    """照抄 VectorStore.hybrid_search_with_rerank 的逻辑"""
    qe = ef([query])
    dense_q = [float(x) for x in qe['dense'][0]]
    row = qe['sparse'][0].tocsr()
    sparse_q = {int(k): float(v) for k, v in zip(row.indices, row.data)}
    expr = f"source == '{source_filter}'" if source_filter else ''

    dense_req = AnnSearchRequest(data=[dense_q], anns_field='dense_vector',
                                 param={"metric_type": "IP", "params": {}},
                                 limit=TOPK, expr=expr)
    sparse_req = AnnSearchRequest(data=[sparse_q], anns_field='sparse_vector',
                                  param={"metric_type": "IP", "params": {}},
                                  limit=TOPK, expr=expr)
    results = client.hybrid_search(collection_name=COLLECTION,
                                   reqs=[dense_req, sparse_req],
                                   ranker=WeightedRanker(1.0, 0.7),
                                   limit=TOPK,
                                   output_fields=['text', 'parent_id', 'parent_content',
                                                  'source', 'timestamp'])
    # 两路命中 → 按 parent_id 去重聚合父块
    parents = {}
    child_hits = []
    for hits in results:
        for ret in hits:
            ent = ret['entity']
            child_hits.append({'text': ent['text'], 'parent_id': ent['parent_id'],
                               'source': ent['source'], 'score': ret['distance']})
            parents.setdefault(ent['parent_id'], {
                'parent_id': ent['parent_id'],
                'parent_content': ent['parent_content'],
                'source': ent['source'],
            })
    parent_list = list(parents.values())
    if len(parent_list) <= TOPM:
        return parent_list, child_hits, False
    pairs = [[query, p['parent_content']] for p in parent_list]
    scores = reranker.predict(pairs)
    ranked = [p for _, p in sorted(zip(scores, parent_list), key=lambda x: x[0], reverse=True)]
    for s, p in zip(scores, parent_list):
        p['rerank_score'] = float(s)
    return ranked[:TOPM], child_hits, True


def main():
    with open(os.path.join(RUN_DIR, 'questions.json'), 'r', encoding='utf-8') as f:
        questions = json.load(f)
    print(f'问题数: {len(questions)}')

    device = 'cuda'
    import torch
    if not torch.cuda.is_available():
        device = 'cpu'
    ef = BGEM3EmbeddingFunction(Config.EMBEDDING_MODEL_PATH, device=device,
                                use_fp16=(device == 'cuda'))
    reranker = CrossEncoder(Config.RERANK_MODEL_PATH, device=device)
    client = MilvusClient(uri=DB_PATH)
    client.load_collection(COLLECTION)
    llm = get_llm()
    prompt_tpl = RAGPrompts.rag_prompt()

    out = []
    diag = []
    for i, item in enumerate(questions, 1):
        t = time.time()
        parents, child_hits, reranked = retrieve(client, ef, reranker, item['question'])
        contexts = [p['parent_content'] for p in parents]
        context = '\n\n'.join(contexts)
        prompt = prompt_tpl.format(question=item['question'], context=context,
                                   phone=Config.CUSTOMER_SERVICE_PHONE)
        answer = llm.invoke(prompt).content.strip()
        out.append({
            'question': item['question'],
            'context': contexts,
            'answer': answer,
            'ground_truth': item['ground_truth'],
        })
        diag.append({
            'id': item['id'],
            'expect_source': item['expect_source'],
            'retrieved_sources': [p['source'] for p in parents],
            'reranked': reranked,
            'child_hits': child_hits,
            'retrieved_parent_ids': [p['parent_id'] for p in parents],
            'answer_len': len(answer),
            'elapsed': round(time.time() - t, 2),
        })
        hit_ok = item['expect_source'] in [p['source'] for p in parents]
        print(f"[{i:02d}/{len(questions)}] {item['id']} {item['question'][:28]} "
              f"| src={[p['source'] for p in parents]} | 期望命中={'Y' if hit_ok else 'N'} "
              f"| {len(answer)}字")

    with open(os.path.join(RUN_DIR, 'eval_set.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with open(os.path.join(RUN_DIR, 'retrieval_diag.json'), 'w', encoding='utf-8') as f:
        json.dump(diag, f, ensure_ascii=False, indent=2)

    miss = [d['id'] for d in diag if d['expect_source'] not in d['retrieved_sources']]
    print(f'完成。期望制度未出现在上下文中的题数: {len(miss)} -> {miss}')
    print(f'参数: hybrid top_k={TOPK}, rerank top_m={TOPM}, 全部制度库混合检索(source_filter=None)')


if __name__ == '__main__':
    main()
