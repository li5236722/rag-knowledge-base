"""
评测脚本 —— 跑评测问题集,统计准确率/响应时间/Token 消耗

用法:
    python eval/evaluate.py

评测策略:LLM-as-Judge,用 Grok 自己判断答案是否包含期望关键信息。
评测三类问题:
    fact     —— 事实性问题,答案应包含具体数字/名词
    reasoning—— 推理性问题,答案需要理解多个片段
    boundary —— 边界问题(知识库无答案),答案必须为"未找到相关信息"
"""

import os
import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from rag_core import RAGSystem
from openai import OpenAI


JUDGE_PROMPT = """你是一个评测员。请判断「实际答案」是否包含「期望答案」中的关键信息。

实际答案:{actual}

期望答案:{expected}

判断规则:
1. 数字、专有名词必须准确匹配
2. 表述方式可以不同,但核心信息要一致
3. 如果期望答案是"未在已上传的文档中找到相关信息",则实际答案也必须是拒绝回答(包含"未找到""没有相关""无相关信息"等字眼即可)
4. 只回答一个字:对 / 错"""


JUDGE_MODEL = os.environ.get("LLM_MODEL", "deepseek-chat")


def judge(actual: str, expected: str, llm_client) -> bool:
    """用 LLM 判断答案是否正确。"""
    try:
        response = llm_client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[
                {"role": "user", "content": JUDGE_PROMPT.format(actual=actual, expected=expected)},
            ],
            temperature=0,
            max_tokens=10,
        )
        verdict = response.choices[0].message.content.strip()
        return "对" in verdict[:3]
    except Exception as e:
        print(f"  Judge 出错: {e}")
        return False


def main():
    # 加载问题集
    questions_path = Path(__file__).parent / "questions.json"
    with open(questions_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    questions = data["questions"]

    # 初始化 RAG
    rag = RAGSystem()
    if not rag.list_documents():
        print("⚠️ 知识库为空,请先运行 streamlit 上传文档,或自动加载 sample_docs/")
        # 自动加载 sample_docs/ 下的所有文档
        sample_dir = Path(__file__).parent.parent / "sample_docs"
        if sample_dir.exists():
            for f in sample_dir.iterdir():
                if f.is_file():
                    print(f"自动加载: {f.name}")
                    count = rag.add_document(str(f))
                    print(f"  切分为 {count} 个片段")

    # Judge 客户端(复用同一个 LLM 提供商)
    judge_client = OpenAI(
        api_key=(
            os.environ.get("LLM_API_KEY")
            or os.environ.get("DEEPSEEK_API_KEY")
            or os.environ.get("XAI_API_KEY")
        ),
        base_url=os.environ.get("LLM_BASE_URL", "https://api.deepseek.com/v1"),
    )

    # 开始评测
    results = []
    stats = {"fact": [0, 0], "reasoning": [0, 0], "boundary": [0, 0]}
    total_latency = 0
    total_tokens = {"prompt": 0, "completion": 0}

    print(f"\n开始评测,共 {len(questions)} 道题...\n")
    print("-" * 80)

    for i, item in enumerate(questions, 1):
        q = item["q"]
        expected = item["expected"]
        qtype = item["type"]

        print(f"[{i}/{len(questions)}] ({qtype}) {q}")

        # 调用 RAG
        result = rag.answer(q)
        actual = result["answer"]
        latency = result["latency"]
        tokens = result["tokens"]

        # 判分
        correct = judge(actual, expected, judge_client)

        stats[qtype][1] += 1
        if correct:
            stats[qtype][0] += 1
        total_latency += latency
        total_tokens["prompt"] += tokens["prompt"]
        total_tokens["completion"] += tokens["completion"]

        verdict = "✓" if correct else "✗"
        print(f"  {verdict} 期望: {expected[:50]}")
        print(f"    实际: {actual[:80]}")
        print(f"    耗时 {latency}s, Tokens {tokens['prompt']}/{tokens['completion']}\n")

        results.append({
            "q": q,
            "expected": expected,
            "actual": actual,
            "correct": correct,
            "type": qtype,
            "latency": latency,
            "tokens": tokens,
        })

        # 防止 API 限流
        time.sleep(0.3)

    # 汇总
    print("=" * 80)
    print("评测结果汇总")
    print("=" * 80)

    total_correct = sum(s[0] for s in stats.values())
    total = sum(s[1] for s in stats.values())
    print(f"\n总体准确率:{total_correct}/{total} = {total_correct/total:.1%}\n")

    for qtype, (correct, count) in stats.items():
        if count > 0:
            print(f"  {qtype:10s}: {correct}/{count} = {correct/count:.1%}")

    print(f"\n平均响应时间:{total_latency/len(questions):.2f}s")
    print(f"总 Token 消耗:输入 {total_tokens['prompt']}, 输出 {total_tokens['completion']}")
    # 按 DeepSeek-chat 价格估算(¥1/M 输入, ¥2/M 输出)
    cost_rmb = total_tokens["prompt"] * 1 / 1_000_000 + total_tokens["completion"] * 2 / 1_000_000
    print(f"预计成本(按 DeepSeek-chat 价格,¥1/M 输入, ¥2/M 输出):¥{cost_rmb:.4f}")

    # 保存详细结果
    output_path = Path(__file__).parent / "results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({
            "summary": {
                "total_accuracy": total_correct / total,
                "by_type": {k: {"correct": v[0], "count": v[1], "accuracy": v[0]/v[1] if v[1] else 0} for k, v in stats.items()},
                "avg_latency": total_latency / len(questions),
                "total_tokens": total_tokens,
                "estimated_cost_rmb": round(cost_rmb, 4),
            },
            "details": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n详细结果已保存到 {output_path}")


if __name__ == "__main__":
    main()
