"""RAGAS 打分：faithfulness / answer_relevancy / context_precision / context_recall

裁判模型：DeepSeek（OpenAI 兼容 https://api.deepseek.com/v1，model=deepseek-chat）
嵌入模型：本地 bge-m3（answer_relevancy 需要）

用法：python score_ragas.py [--limit N]
"""
import os
import sys
import json
import argparse

RUN_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = str(__import__('pathlib').Path(__file__).resolve().parents[3])
sys.path.insert(0, REPO)

from datasets import Dataset                                    # noqa: E402
from openai import OpenAI                                       # noqa: E402
from ragas import evaluate                                      # noqa: E402
from ragas.run_config import RunConfig                          # noqa: E402
from ragas.llms import llm_factory                              # noqa: E402
from ragas.embeddings import LangchainEmbeddingsWrapper         # noqa: E402
from langchain_community.embeddings import HuggingFaceEmbeddings as LCHF  # noqa: E402
from ragas.metrics import (                                     # noqa: E402
    Faithfulness, AnswerRelevancy, LLMContextPrecisionWithReference, LLMContextRecall,
)
from base import Config                                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    with open(os.path.join(RUN_DIR, 'eval_set.json'), 'r', encoding='utf-8') as f:
        data = json.load(f)
    if args.limit:
        data = data[:args.limit]
    print(f'样本数: {len(data)}')

    dataset = Dataset.from_dict({
        'user_input': [d['question'] for d in data],
        'response': [d['answer'] for d in data],
        'retrieved_contexts': [d['context'] for d in data],
        'reference': [d['ground_truth'] for d in data],
    })

    api_key = Config.DASHSCOPE_API_KEY or os.environ.get('DEEPSEEK_API_KEY')
    client = OpenAI(api_key=api_key, base_url=Config.DASHSCOPE_BASE_URL)
    llm = llm_factory(Config.LLM_MODEL, provider='openai', client=client)
    # answer_relevancy 需要 embed_query / embed_documents（langchain 风格），故用 bge-m3 包一层
    embeddings = LangchainEmbeddingsWrapper(LCHF(
        model_name=Config.EMBEDDING_MODEL_PATH,
        model_kwargs={'device': 'cuda'},
        encode_kwargs={'normalize_embeddings': True},
    ))

    metrics = [
        Faithfulness(),
        AnswerRelevancy(),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
    ]
    run_config = RunConfig(timeout=300, max_workers=3, max_retries=2)

    result = evaluate(dataset=dataset, metrics=metrics, llm=llm,
                      embeddings=embeddings, run_config=run_config)
    print(result)

    df = result.to_pandas()
    detail_path = os.path.join(RUN_DIR, 'ragas_detail.csv')
    df.to_csv(detail_path, index=False, encoding='utf-8-sig')

    scores = {}
    score_cols = [c for c in df.columns if c not in
                  ('user_input', 'response', 'retrieved_contexts', 'reference')]
    for c in score_cols:
        try:
            scores[c] = round(float(df[c].mean()), 4)
        except Exception:
            pass
    out = {
        'metrics': scores,
        'n_samples': len(df),
        'judge_llm': Config.LLM_MODEL,
        'judge_base_url': Config.DASHSCOPE_BASE_URL,
        'embeddings': 'local bge-m3',
        'run_config': {'max_workers': 3, 'max_retries': 2, 'timeout': 300},
        'columns': score_cols,
    }
    with open(os.path.join(RUN_DIR, 'ragas_scores.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
