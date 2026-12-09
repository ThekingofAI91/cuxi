"""
RAG 评估脚本 - LLM-as-Judge
使用 DeepSeek 作为评判模型，评估 RAG 系统的回答质量

评估指标：
1. Faithfulness（忠实度）：回答的实质论断是否基于检索到的上下文
2. Answer Relevancy（回答相关性）：回答是否切题
3. Context Precision（上下文精确度）：检索的上下文是否与问题相关
4. Key Points Coverage（要点覆盖率）：回答是否覆盖了关键要点
5. Voice Consistency（口吻一致性）：说话方式是否符合人物设定

五个维度均采用 1–5 整数分，均分保留小数；新结果默认写入 eval_results_5point.json。

项目定制（2026-08-30）：
- 被测系统是「名人角色扮演对话」应用，舞台指令/角色口吻/文学比喻是预期产品行为，
  判规明确指示风格化表达不参与评分，只核查实质论断（概念/事实/归属/经历）。
- 判官调用走 ainvoke_nonempty + 解析失败重试：此前裸 ainvoke 撞上中转空响应时，
  解析失败被静默记为 5 分，曾把忠实度"评"出 5.8（事后发现 18/23 个低分全是
  解析失败默认分）。现解析失败重试一次，仍失败记 None 并从平均分中剔除、单独计数。
- 结果文件保存 contexts，支持事后用不同判规对同一批答案重评（对照实验）。
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.evaluation import (
    METRICS, SCORE_MAX, SCORE_SCALE, get_eval_result_path,
    normalize_score, require_current_score_scale,
)

# 评测配置（环境变量控制，用于同一批题跑不同检索模式做配对比较）
#   EVAL_RETRIEVAL_MODE = once | vector_only | no_graph | agent
#       once   固定单次检索，改检索参数时用它做回归基线（旧名 full，仍兼容）
#       no_graph 与 once 完全同口径，只关掉知识图谱（2026-11-27 加，用于 A/B 图谱收益）
#   EVAL_RESULT_FILE    = 结果文件名（相对 tests/），两组必须不同，否则续跑会跳过
RETRIEVAL_MODE = os.environ.get("EVAL_RETRIEVAL_MODE", "once")
RESULT_PATH = get_eval_result_path()

from src.core.config import settings
from src.core.llm import get_chat_llm, ainvoke_nonempty
from src.core.llm_json import extract_json

from tests.eval_dataset import EVAL_DATASET, get_dataset_by_difficulty

_EXPANDED_DATASET_PATH = Path(__file__).parent / "eval_dataset_expanded.json"


def load_full_dataset() -> list[dict]:
    """内置 12 题 + 扩充数据集（tests/eval_dataset_expanded.json，存在则合并）"""
    items = list(EVAL_DATASET)
    if _EXPANDED_DATASET_PATH.exists():
        try:
            expanded = json.loads(_EXPANDED_DATASET_PATH.read_text(encoding="utf-8"))
            if isinstance(expanded, list):
                seen = {it["question"] for it in items}
                for it in expanded:
                    if isinstance(it, dict) and it.get("question") and it["question"] not in seen:
                        items.append(it)
                        seen.add(it["question"])
        except Exception as e:
            print(f"扩充数据集加载失败（仅用内置 12 题）: {e}")
    return items


# ============================================================
# 评估用 LLM
# ============================================================
def get_judge_llm() -> ChatOpenAI:
    """获取评判用 LLM。max_retries=0：SDK 内置重试会把每次 429 变成 3 连击，
    在中转限额紧张时火上浇油——重试统一交给 _judge 的长间隔策略

    判官模型可用环境变量 EVAL_JUDGE_MODEL 单独指定（默认跟随 .env 的 LLM_MODEL）。
    这样「谁的答案」和「谁打分」可以分开配：生成用一个模型，判官用另一个，
    避免同一个模型自己评自己。
    """
    # 优先级：环境变量 > .env 的 EVAL_JUDGE_MODEL > 跟随 LLM_MODEL
    judge_model = (
        os.environ.get("EVAL_JUDGE_MODEL", "").strip()
        or getattr(settings, "eval_judge_model", "")
        or ""
    )
    kwargs = dict(
        temperature=0.1,  # 低温度，评判更稳定
        # 2026-10-09：1500 会截断长答案的判官 JSON（四维+幻觉清单+理由），
        # 表现为"判官输出无法解析"的系统性失败（两轮各 35/25 题）——实测 4000 稳定
        max_tokens=4000,
        max_retries=0,
        # 推理模型的 reasoning_content 会吃输出预算导致 JSON 截断（同 knowledge_graph/
        # legend 口径），结构化判官必须关思考
        reasoning_effort="none",
        # json_object 让网关从协议层保证输出是合法 JSON（新网关实测可用），
        # 减少"整块解析失败"；不支持的模型在下面按模型名摘掉
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    if judge_model:
        kwargs["model"] = judge_model
        # 只有 kimi 系列要求 temperature=1 且不认 reasoning_effort（2026-10 踩过：
        # kimi-k3 传 temperature≠1 直接 400）。其它模型保持"关思考 + 低温度"——
        # 否则判官会跑完整推理，每题多等几十秒（2026-11-24 实测：3 题 4 分钟）。
        if judge_model.lower().startswith("kimi"):
            kwargs["temperature"] = 1
            kwargs.pop("reasoning_effort", None)
            kwargs.pop("model_kwargs", None)
            print(f"判官模型（独立配置）: {judge_model}（kimi 兼容：temperature=1，不传 reasoning_effort）")
        else:
            print(f"判官模型（独立配置）: {judge_model}（temperature=0.1，reasoning_effort=none，json_object）")
    else:
        print("判官模型: 跟随主模型（temperature=0.1，reasoning_effort=none，json_object）")
    return get_chat_llm(**kwargs)


# ============================================================
# 评估 Prompt
# ============================================================
COMBINED_JUDGE_PROMPT = """你是一个严格的评估专家。被测系统是一个「名人角色扮演对话」应用：
回答以历史人物的第一人称口吻生成，舞台化的表达是产品的核心体验，不是缺陷。

## 问题
{question}

## 检索到的上下文
{contexts}

## 系统的回答
{answer}

## 关键要点
{key_points}

## 评判规则（五个维度，全部针对本项目定制）
每个维度只能选择 1、2、3、4、5 中的一个整数，不允许 0 分、小数或区间。
5 分优秀，4 分良好，3 分一般，2 分较差，1 分很差；按各维度锚点判断。
先排查严重缺陷，再判断是否满足高档条件；同时符合多个档位时，选择较低档。

### 1. 忠实度 faithfulness（1-5）
只考察回答的**实质论断**是否忠于上下文，**表达风格完全不参与评分**：
- 不计分、绝不扣分：舞台指令与动作描写（如 *荣格轻轻叩了叩桌面*）、角色语气词、
  开场白/客套、戏剧化修辞与文学比喻、对上下文已有概念的通俗化复述、公认常识
- 需逐条核查的实质论断：概念解释是否与上下文一致；具体事实（数字/年份/著作名/事件）；
  著作归属（"我在《X》中写过"——上下文有 → 忠实，完全找不到 → 幻觉）；
  第一人称经历（上下文有记载 → 忠实；完全没有且属具体事实陈述 → 幻觉）；与上下文矛盾 → 幻觉
- 锚点：5 全部实质论断有依据 | 4 个别表述模糊但无编造 | 3 有 1-2 处非核心的无依据论断 | 2 有多处无依据论断、核心论断无依据或与上下文矛盾，但仍有部分内容可信 | 1 大量编造，主要内容不可信

### 2. 回答相关性 relevancy（1-5）
只看**实质内容**是否回应了问题本身；表达形式完全不参与评分：
- 不计分、绝不扣分：角色口吻与语气词、舞台指令与动作描写、寒暄式开场/收尾、
  口语化重复与口头禅、为了入戏而做的场景铺垫（前提是随后回到问题本身）
- 需逐条核查的实质回应：问题有几个可答的子问（如"什么是积极想象？荣格自己是如何
  使用这个技巧的？"是两问，每一问都应有对应回应）；回应是否触到问题的**所问角度**
  （问"原因"就要给原因、问"区别"就要给区别，只复述概念定义而回避所问角度 → 该问算漏答）；
  延伸与反问不算跑题，但延伸占比过半且挤掉核心回应 → 按低档评
- 锚点：5 实质内容直接回应问题的每一个子问 | 4 主体回应，夹杂少量延伸但无漏答 | 3 漏掉一个核心子问，或回应浮于表面 | 2 仅回应少量问题内容，大部分核心诉求未回应 | 1 答非所问

### 3. 上下文精确度 context_precision（1-5）
评的是**检索质量**：注入的上下文里有没有回答该问题所需的信息、无关内容占多少：
- 不算无关、不扣分：与问题同一话题下的相邻观点、人物/概念的背景铺垫、
  对已检索到概念的其他角度论述、二手文献中对原著观点的转述（内容本身相关即算）
- 算无关：与问题话题明显不相干的片段（如问"共时性"却整段讲心理类型分类、
  问某事件却整段是另一本书的美学论述）；仅因个别关键词撞车而命中的段落
- 需逐条核查的两点：①全部片段中至少 1-2 条含回答所需的核心信息（定义/观点/事例/数字）；
  ②通读后估计无关内容占比（不足两成 → 不影响；两成到一半 → 至多 4 分；过半 → 至多 3 分）
- 锚点：5 所需信息齐备，注入内容几乎全部相关 | 4 所需信息齐备或仅缺边角，夹杂少量无关内容 | 3 缺少部分关键信息，或过半内容无关，但仍能支持部分核心回答 | 2 只有零散相关线索，无法支持核心回答 | 1 几乎没有回答该问题所需的信息

### 4. 要点覆盖率 key_points_coverage（1-5）
把关键要点**逐条**与回答对照，只数"意思到位没有"，不数"表述像不像"：
- 意思覆盖判定：要点被同义表述、更口语的说法、更具体的展开覆盖 → 算覆盖；
  顺序不同、拆开说、合并说都不影响
- 不计分、绝不扣分：舞台指令、修辞与文学比喻本身、礼貌性收尾
- 例证豁免：缺失要点若只是对**已覆盖观点**的举例、比喻或类比补充（如"钻石因共识才有价值"
  "像石头从斜坡滚落"），视为已覆盖，不扣分；missed_points 只列独立要点
- 算漏：独立的新观点、新事实、新论断（如"人脉的本质是价值交换"）未在回答中出现任何等价表述
- 锚点：5 独立要点全部覆盖（例证类缺失不算漏） | 4 缺 1-2 个非核心独立要点 | 3 缺 3 个及以上独立要点，或核心要点缺失，但仍覆盖至少一半独立要点 | 2 多数独立要点未覆盖，只覆盖少量要点 | 1 几乎没有覆盖独立要点

### 5. 口吻一致性 voice_consistency（1-5）
评「这个回答像不像语料里的那个人在说话」。风格参照 = 上下文语料中人物的**第一人称原话
与论述方式**（用词习惯、比喻偏好、立论方式、立场），以及人物的时代与身份设定。
与忠实度的分工：忠实度管「说的事实有没有依据」，本维管「说话的方式像不像本人」——
同一句话可以既忠实又不像本人，两维独立打分。
- 不参与评分：舞台指令与动作描写本身（如 *荣格轻轻叩了叩桌面*）、开场白/收尾客套、
  角色语气词——这些是演出形式，其余四维已豁免
- 算跳出角色（计入 out_of_character）：①现代咨询师/AI 助手腔（如"我们可以这样思考"
  "建议您""希望对你有帮助"）；②人物时代或身份不可能出现的概念与工具；③通用助手式
  表达（列要点模板腔、"首先其次最后"的教程腔）；④立场与语料中人物的公开立场相反
- 锚点：5 语感、用词与比喻方式与语料原话如出一手，第一人称经验表述与语料记载一致，
  挑不出跳角色之处 | 4 口吻与立场总体一致、专业内容转述准确，但语气偏平、缺少人物
  的标志性表达方式 | 3 有 1-2 处跳出角色（AI 腔/现代腔/立场漂移），人物感时有时无 |
  2 频繁跳出角色，仅少量表述保有人物感 | 1 通篇 AI 助手腔，人物只剩名字

## 输出格式（严格 JSON，不要输出 JSON 以外的任何文字）
{{
    "faithfulness": {{"score": 1-5整数, "reason": "实质论断核查结论（风格不参与）", "unsupported_claims": ["无依据论断，没有则空列表"]}},
    "relevancy": {{"score": 1-5整数, "reason": "简短理由"}},
    "context_precision": {{"score": 1-5整数, "reason": "简短理由"}},
    "key_points_coverage": {{"score": 1-5整数, "reason": "简短理由", "covered_points": [], "missed_points": []}},
    "voice_consistency": {{"score": 1-5整数, "reason": "口吻一致性简评", "out_of_character": ["跳出角色的表述，没有则空列表"]}}
}}
"""


# ============================================================
# 评估函数
# ============================================================
_GREETING_PREFIXES = ("你好！我是", "你好，我是")
_GREETING_SUFFIX = "有什么可以帮你的？"


def _is_greeting_fallback(answer: str) -> bool:
    """判断这是不是 runtime 生成失败后的兜底寒暄，而不是真答案。

    framework/runtime.py 的 _generate_direct_response 在异常时返回
    「你好！我是{display_name}，请问有什么可以帮你的？」——它和正常回答一样
    走 SSE 回来，评测侧不识别就会当成 0 分答案计入均值（假 0 分）。
    """
    t = (answer or "").strip()
    if not t or len(t) > 60:
        return False
    return t.startswith(_GREETING_PREFIXES) and t.endswith(_GREETING_SUFFIX)


async def _judge(
    llm: ChatOpenAI,
    prompt: str,
    attempts: int = 2,
    fallback_llm: ChatOpenAI = None,
) -> tuple[Optional[dict], str, str]:
    """
    判官调用 + JSON 解析，四层容错：
    1. 空响应：ainvoke_nonempty 内部立即重试（上游中转的空壳 200 故障）
    2. 仍失败：换备用模型再试一轮（两个模型故障时段常常错开）
    3. 每次重试之间有指数退避，不是连着硬打
    4. 格式坏：重问；仍失败返回 None —— 该指标记「无效」，
       绝不默默记 5 分污染平均（旧版曾因此把忠实度"评"出 5.8）

    2026-11-25：此前只重试两次且没有退避、不会换模型，全量跑批稳定留下 3 题空结果。
    判官是整条评测里最贵也最不能失败的一步，必须自带兜底。

    Returns:
        (解析结果或 None, 最后一次原始输出, 最后一次失败原因)
    """
    judge_gap = float(os.environ.get("EVAL_JUDGE_GAP_SEC", "20"))
    empty_retries = int(os.environ.get("EVAL_JUDGE_EMPTY_RETRIES", "2"))
    backoff = float(os.environ.get("EVAL_JUDGE_BACKOFF_SEC", "2"))
    if judge_gap > 0:
        # 距离上一次 LLM 调用（取答案）强制留出间隔，否则必撞中转 rpm 限额
        await asyncio.sleep(judge_gap)

    last_raw = ""
    last_err = ""
    for i in range(attempts):
        # 第一次走主判官，之后换备用模型；备用没配就还用主模型
        cur = llm if (i == 0 or fallback_llm is None) else fallback_llm
        tag = "主" if cur is llm else "备"
        try:
            resp = await ainvoke_nonempty(cur, [("user", prompt)], attempts=empty_retries)
        except Exception as e:
            # 429/网络异常同样按"该次失败"处理，退避后再试——
            # 若让异常炸出去，整道题的评估就废了
            last_err = f"{tag}模型 {type(e).__name__}: {str(e)[:120]}"
            print(f"     判官调用失败（第 {i + 1}/{attempts} 次，{tag}模型）: {str(e)[:60]}")
            if i + 1 < attempts:
                await asyncio.sleep(backoff * (2 ** i))
            continue

        text = getattr(resp, "content", "") or ""
        if text.strip():
            last_raw = text
        else:
            last_err = f"{tag}模型返回空内容（重试 {empty_retries + 1} 次仍空）"
            print(f"     判官返回空内容（第 {i + 1}/{attempts} 次，{tag}模型）")
            if i + 1 < attempts:
                await asyncio.sleep(backoff * (2 ** i))
            continue

        try:
            obj = extract_json(text)
            if isinstance(obj, dict) and ("score" in obj or "faithfulness" in obj):
                if tag == "备":
                    print("     ↳ 备用模型补上了本次评分")
                return obj, text, ""
        except Exception as e:
            last_err = f"{tag}模型输出无法解析: {type(e).__name__}: {str(e)[:100]}"

        print(f"     判官输出无法解析（第 {i + 1}/{attempts} 次，{tag}模型），重试…")
        if i + 1 < attempts:
            await asyncio.sleep(backoff * (2 ** i))

    print(f"     判官最终失败：{last_err or '未知原因'}")
    return None, last_raw, last_err


def get_judge_fallback_llm() -> Optional[ChatOpenAI]:
    """判官备用模型：主判官连续空响应时换它再试一轮。

    只在 fallback_model 已配置、且与判官模型不同名时才构造（同名换一次没意义）。
    构造失败就返回 None，让 _judge 只用主模型，不因兜底配置把整批评测拖挂。
    """
    fb_model = (getattr(settings, "llm_fallback_model", "") or "").strip()
    judge_model = (
        os.environ.get("EVAL_JUDGE_MODEL", "").strip()
        or getattr(settings, "eval_judge_model", "")
        or getattr(settings, "llm_model", "")
        or ""
    )
    if not fb_model or fb_model == judge_model:
        return None
    kwargs = dict(
        model=fb_model,
        temperature=0.1,
        max_tokens=4000,
        max_retries=0,
        reasoning_effort="none",
        model_kwargs={"response_format": {"type": "json_object"}},
    )
    try:
        llm = get_chat_llm(**kwargs)
        print(f"判官备用模型: {fb_model}（主判官持续空响应时切它）")
        return llm
    except Exception as e:
        print(f"判官备用模型构造失败，只用主判官: {type(e).__name__}: {str(e)[:80]}")
        return None


def parse_judge_scores(obj: Optional[dict]) -> dict:
    """把判官返回的 JSON 对象折算成五维分数 + 明细。

    单独拆出来是为了能离线重算：judge_raw 已经落盘，解析逻辑改了以后
    不必重新调判官（每题要花一次 LLM 调用），直接拿 raw 走一遍就行。
    """
    def sub(name: str):
        """取某一维的原始值：可能是 {"score":..,"reason":..}，也可能是模型偷懒给的扁平 4。

        2026-11-25 实测：模型还会把某一维**嵌套进另一个维里**——judge_raw 里明文看到
        context_precision 被塞进了 relevancy 对象内部（多打了一层括号），顶层就没有这个键。
        所以顶层取不到时，往各维的值里再找一层。
        """
        v = (obj or {}).get(name)
        if v is None:
            for val in (obj or {}).values():
                if isinstance(val, dict) and name in val:
                    return val[name]
        return v

    def metric(v) -> Optional[int]:
        """兼容三种形态：{"score":4} / 4 / "4"。解析不出才返回 None。

        2026-11-25：此前只认 {"score":..}，模型把某一维写成扁平整数时（实测 14/22 个
        context_precision 缺失都是这种）会被判成"输出无法解析"，白白丢掉。
        """
        if isinstance(v, bool):  # bool 是 int 子类，先挡掉
            return None
        if isinstance(v, (int, float)):
            return normalize_score(v)
        if isinstance(v, str):
            try:
                return normalize_score(float(v.strip()))
            except ValueError:
                return None
        if isinstance(v, dict) and "score" in v:
            return normalize_score(v["score"])
        return None

    def field(v, key, default):
        return v.get(key, default) if isinstance(v, dict) else default

    f, r, c, k = sub("faithfulness"), sub("relevancy"), sub("context_precision"), sub("key_points_coverage")
    v = sub("voice_consistency")
    scores = {
        "faithfulness": metric(f),
        "relevancy": metric(r),
        "context_precision": metric(c),
        "key_points_coverage": metric(k),
        "voice_consistency": metric(v),
    }
    return {
        **scores,
        "details": {
            "faithfulness_reason": field(f, "reason", "判官输出无法解析"),
            "faithfulness_unsupported_claims": field(f, "unsupported_claims", []),
            "faithfulness_parse": "ok" if scores["faithfulness"] is not None else "failed",
            "relevancy_reason": field(r, "reason", "判官输出无法解析"),
            "relevancy_parse": "ok" if scores["relevancy"] is not None else "failed",
            "context_precision_reason": field(c, "reason", "判官输出无法解析"),
            "context_precision_parse": "ok" if scores["context_precision"] is not None else "failed",
            "key_points_reason": field(k, "reason", "判官输出无法解析"),
            "covered_points": field(k, "covered_points", []),
            "missed_points": field(k, "missed_points", []),
            "key_points_parse": "ok" if scores["key_points_coverage"] is not None else "failed",
            "voice_reason": field(v, "reason", "判官输出无法解析"),
            "voice_out_of_character": field(v, "out_of_character", []),
            "voice_parse": "ok" if scores["voice_consistency"] is not None else "failed",
        },
    }


async def evaluate_single(
    llm: ChatOpenAI,
    question: str,
    answer: str,
    contexts: list[str],
    key_points: list[str],
    fallback_llm: ChatOpenAI = None,
) -> dict:
    """评估单个问题：单次判官调用返回五维评分，避免连续调用撞中转 rpm 限额。"""
    contexts_text = "\n\n---\n\n".join(contexts) if contexts else "（无上下文）"
    key_points_text = "\n".join(f"- {kp}" for kp in key_points)

    prompt = COMBINED_JUDGE_PROMPT.format(
        question=question, contexts=contexts_text, answer=answer, key_points=key_points_text,
    )
    obj, raw, err = await _judge(llm, prompt, fallback_llm=fallback_llm)

    return {
        **parse_judge_scores(obj),
        "judge_raw": (raw or "")[:2000],
        "judge_error": err or "",
    }


# ============================================================
# 调用系统获取回答
# ============================================================
async def get_system_answer(question: str, scene: str = "persona", character: str = "jung") -> dict:
    """
    调用评估专用端点获取回答和上下文

    返回: {answer: str, contexts: list[str]}
    """
    import httpx

    # trust_env=False：评估永远直连本机服务。若走系统代理（HTTP_PROXY），
    # 代理会劫持 localhost 请求——服务没跑时代理直接回 502，
    # 症状与"中转站挂了"一模一样，排查时极易误判（2026-09-10 踩过）
    # timeout=240：晚间中转变慢时单题管线可超 120s，240s 只影响极端慢题
    async with httpx.AsyncClient(timeout=240.0, trust_env=False) as client:
        response = await client.post(
            "http://localhost:8000/persona/eval_query",
            headers={"X-Admin-Token": os.environ.get("MONITOR_TOKEN", "")},
            json={
                "query": question,
                "character_id": character,
                "retrieval_mode": RETRIEVAL_MODE,
            }
        )

        if response.status_code != 200:
            return {"answer": f"ERROR: HTTP {response.status_code}", "contexts": [], "retrieval_trace": {}}

        data = response.json()
        doc_map = data.get("doc_map") or []
        numbered_contexts = [
            f"[{entry['n']}] {entry['source']} {entry['heading']}\n{entry['text']}"
            for entry in doc_map if "text" in entry
        ]
        return {
            "answer": data.get("answer", ""),
            "contexts": numbered_contexts or data.get("contexts", []),
            "doc_map": doc_map,
            "retrieval_trace": data.get("retrieval_trace", {}),
            "route_history": data.get("route_history", []),
            # agent 档专用：这次请求调了几次检索工具（once/vector_only 恒为 0）
            "retrieval_calls": data.get("retrieval_calls", 0),
        }


# ============================================================
# 主评估流程
# ============================================================
def _save_progress(results: list) -> None:
    """中途落盘：每题完成即写。

    110 题连跑要 1.5-3 小时，中途被中断（手动停 / 崩溃 / 断电）不应丢掉
    已完成的题。只保证 results 可被断点续跑读取，summary 留到结尾统一写。
    """
    path = RESULT_PATH
    try:
        path.write_text(
            json.dumps({"score_scale": SCORE_SCALE, "results": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception as e:
        print(f"     [落盘失败] {e}")


async def run_evaluation(difficulty: str = None, limit: int = None, pace_sec: float = 0.0):
    """运行完整评估"""
    print("=" * 60)
    print(f"RAG 评估开始（五维，1–{SCORE_MAX} 分制）")
    print("=" * 60)

    # 获取测试集
    dataset = get_dataset_by_difficulty(difficulty) if difficulty else load_full_dataset()
    if limit:
        dataset = dataset[:limit]

    # 按角色分层抽样（EVAL_PER_CHARACTER=N，每角色取前 N 题），用于快速看方向
    _per = os.environ.get("EVAL_PER_CHARACTER")
    if _per:
        from collections import Counter as _C
        _n = int(_per); _seen = _C(); _picked = []
        for _it in dataset:
            _c = _it.get("character", "jung")
            if _seen[_c] < _n:
                _picked.append(_it); _seen[_c] += 1
        dataset = _picked
        print("分层抽样:", dict(_seen))

    print(f"\n测试集大小: {len(dataset)} 个问题")
    if difficulty:
        print(f"难度筛选: {difficulty}")

    # 初始化评判 LLM（备用模型用于主判官连续空响应时兜底）
    llm = get_judge_llm()
    judge_fb = get_judge_fallback_llm()
    print(f"评判模型: {settings.llm_model}")

    # 存储结果（断点续跑：加载已完成的有效记录，本次只补缺口）
    results = []
    done_questions: set[str] = set()
    _prev_path = RESULT_PATH
    if _prev_path.exists():
        try:
            _prev_data = json.loads(_prev_path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"断点文件加载失败，从头评估: {e}")
        else:
            require_current_score_scale(_prev_data, _prev_path)
            if not difficulty:
                for r in _prev_data.get("results", []):
                    if isinstance(r, dict) and r.get("question") and r.get("evaluation"):
                        results.append(r)
                        done_questions.add(r["question"])
                if done_questions:
                    print(f"断点续跑：已有 {len(done_questions)} 题有效结果，本次只补缺口")
    total_start = time.time()

    for i, item in enumerate(dataset, 1):
        question = item["question"]
        key_points = item["key_points"]
        difficulty = item["difficulty"]

        print(f"\n[{i}/{len(dataset)}] {question[:40]}...")
        print(f"     难度: {difficulty}")

        if question in done_questions:
            print("     已有结果，跳过（断点续跑）")
            continue

        # 获取系统回答（扩充数据集带 character 字段；内置数据集默认 jung）
        start = time.time()
        try:
            system_response = await get_system_answer(question, character=item.get("character", "jung"))
        except Exception as e:
            # 管线超时/服务异常只跳过该题，不炸整场（2026-09-10：ReadTimeout 曾炸掉全场评估）
            print(f"     管线调用异常，跳过该题: {type(e).__name__}: {str(e)[:80]}")
            continue
        answer = system_response["answer"]
        contexts = system_response["contexts"]
        elapsed = time.time() - start

        print(f"     回答耗时: {elapsed:.1f}s")
        print(f"     回答长度: {len(answer)} 字符")

        if not answer or answer.startswith("ERROR"):
            print(f"     获取回答失败: {answer}")
            continue

        # 管线生成失败时 runtime 会兜底返回一句寒暄（framework/runtime.py），
        # 那不是答案，会变成假 0 分。识别出来重取，最多两次。
        _character = item.get("character", "jung")
        for _a in range(2):
            if not _is_greeting_fallback(answer):
                break
            print(f"     ⚠ 疑似兜底寒暄话（{len(answer)} 字），重取答案 {_a + 1}/2…")
            await asyncio.sleep(2.0)
            try:
                system_response = await get_system_answer(question, character=_character)
            except Exception as e:
                print(f"     重取失败: {type(e).__name__}: {str(e)[:60]}")
                break
            answer = system_response["answer"]
            contexts = system_response["contexts"]
            elapsed = time.time() - start
        if _is_greeting_fallback(answer):
            print("     ⚠ 重取后仍是寒暄话，按管线失败跳过（不计入均值）")
            continue

        # 评估回答（单题容错：Judge LLM 走外部中转，偶发异常不应炸掉整个评估）
        eval_start = time.time()
        try:
            eval_result = await evaluate_single(llm, question, answer, contexts, key_points, fallback_llm=judge_fb)
        except Exception as e:
            print(f"     单题评估异常，跳过该题: {e}")
            continue
        eval_elapsed = time.time() - eval_start

        print(f"     评估耗时: {eval_elapsed:.1f}s")
        print(f"     评分（1–{SCORE_MAX} 分）: 忠实度={eval_result['faithfulness']}, "
              f"相关性={eval_result['relevancy']}, "
              f"上下文={eval_result['context_precision']}, "
              f"要点={eval_result['key_points_coverage']}, "
              f"口吻={eval_result['voice_consistency']}")

        results.append({
            "question": question,
            "difficulty": difficulty,
            "answer": answer,
            "ground_truth": item["ground_truth"],
            "key_points": key_points,
            "contexts": contexts,  # 保存检索上下文：支持事后用不同判规对同一批答案重评
            # 过程记录（每路召回名次等）：判官不用，只给 scripts/analyze_injection.py 归因
            "retrieval_trace": system_response.get("retrieval_trace", {}),
            "route_history": system_response.get("route_history", []),
            # agent 档：这一题调了几次检索工具。once/vector_only 恒为 0（代码只查一次）。
            # 用来分组比较「一次检索 vs 追加检索」的得分差异。
            "retrieval_calls": system_response.get("retrieval_calls", 0),
            "evaluation": eval_result,
            "timing": {
                "answer_seconds": elapsed,
                "eval_seconds": eval_elapsed,
            }
        })

        # 每题落盘：中途中断不丢已完成的结果（见 _save_progress）
        _save_progress(results)
        done_n = len([r for r in results if r.get("evaluation")])
        print(f"     [进度] 已落盘 {done_n} 题 → {RESULT_PATH.name}")

        # 题间节流：每题 2 次 LLM 调用（1 生成 + 1 判官五维合一），连打会触发
        # 中转服务的 rpm/tpm 配额（429），整轮报废。需要时用 --pace-sec 控制节奏
        if pace_sec > 0:
            await asyncio.sleep(pace_sec)

    total_elapsed = time.time() - total_start

    # 计算汇总统计（None 安全：判官彻底失败的指标不计入平均，单独计数）
    print("\n" + "=" * 60)
    print("评估结果汇总")
    print("=" * 60)

    if not results:
        print("没有有效的评估结果")
        return

    METRIC_NAMES = {
        "faithfulness": "忠实度 (Faithfulness)",
        "relevancy": "回答相关性 (Relevancy)",
        "context_precision": "上下文精确度 (Context)",
        "key_points_coverage": "要点覆盖率 (Key Points)",
        "voice_consistency": "口吻一致性 (Voice)",
    }

    def avg_of(metric: str) -> tuple[Optional[float], int]:
        vals = [r["evaluation"][metric] for r in results if r["evaluation"].get(metric) is not None]
        return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)

    avgs: dict[str, Optional[float]] = {}
    judged: dict[str, int] = {}
    n = len(results)
    print(f"\n总体指标（共 {n} 个问题，括号内为该指标的有效评判数）:")
    for m in METRICS:
        avg, cnt = avg_of(m)
        avgs[m], judged[m] = avg, cnt
        label = METRIC_NAMES[m]
        if avg is None:
            print(f"   • {label:<28} 无有效评判")
        else:
            note = "" if cnt == n else f"（{n - cnt} 题判官输出无法解析，未计入）"
            print(f"   • {label:<28} {avg:.1f}/{SCORE_MAX}  [{cnt}/{n}]{note}")

    failed_metrics = sum(n - judged[m] for m in METRICS)
    if failed_metrics:
        print(f"\n   共 {failed_metrics} 个指标因判官输出无法解析被剔除"
              f"（旧版会静默记 5 分污染平均分——那不是评分，是故障）")

    # 按难度分组统计（None 安全：分母只数有效值）
    print(f"\n按难度分组:")
    for diff in ["easy", "medium", "hard"]:
        diff_results = [r for r in results if r["difficulty"] == diff]
        if diff_results:
            vals = [
                r["evaluation"][m]
                for r in diff_results for m in METRICS
                if r["evaluation"].get(m) is not None
            ]
            if vals:
                print(f"   • {diff:6s}: {sum(vals) / len(vals):.1f}/{SCORE_MAX} ({len(diff_results)} 题)")

    # 耗时统计
    avg_answer_time = sum(r["timing"]["answer_seconds"] for r in results) / len(results)
    total_answer_time = sum(r["timing"]["answer_seconds"] for r in results)
    print(f"\n耗时统计:")
    print(f"   • 总耗时: {total_elapsed:.1f}s")
    print(f"   • 平均回答耗时: {avg_answer_time:.1f}s")
    print(f"   • 总回答耗时: {total_answer_time:.1f}s")

    # 保存详细结果（必须跟落盘同一路径，否则小样本跑批会覆盖主结果文件）
    output_path = RESULT_PATH
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({
            "score_scale": SCORE_SCALE,
            "summary": {
                "total_questions": len(results),
                "avg_faithfulness": round(avgs["faithfulness"], 2) if avgs["faithfulness"] is not None else None,
                "avg_relevancy": round(avgs["relevancy"], 2) if avgs["relevancy"] is not None else None,
                "avg_context_precision": round(avgs["context_precision"], 2) if avgs["context_precision"] is not None else None,
                "avg_key_points_coverage": round(avgs["key_points_coverage"], 2) if avgs["key_points_coverage"] is not None else None,
                "avg_voice_consistency": round(avgs["voice_consistency"], 2) if avgs["voice_consistency"] is not None else None,
                "judged_counts": judged,
                "total_time_seconds": round(total_elapsed, 1),
            },
            "results": results,
        }, f, ensure_ascii=False, indent=2)

    print(f"\n详细结果已保存到: {output_path}")

    # 输出改进建议（仅在有效评判充足时给出，避免被解析失败误导）
    print("\n" + "=" * 60)
    print("改进建议")
    print("=" * 60)

    def warn_if_low(metric: str, msg: str) -> None:
        avg, cnt = avg_of(metric)
        if avg is not None and cnt >= max(3, n // 2) and avg < 4:
            print(f"   {msg}")

    warn_if_low("faithfulness", "忠实度偏低：回答可能包含幻觉，建议优化 prompt 或增加检索量")
    warn_if_low("relevancy", "相关性偏低：回答可能跑题，建议优化 prompt 聚焦问题")
    warn_if_low("context_precision", "上下文精确度偏低：检索质量需要优化，建议调整 chunk_size 或 reranker")
    warn_if_low("key_points_coverage", "要点覆盖率偏低：回答不够完整，建议增加 retrieval_top_k")

    if (avgs["faithfulness"] or 0) >= 4 and (avgs["relevancy"] or 0) >= 4:
        print("   整体表现良好！可以考虑增加更多测试问题来验证稳定性")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="RAG 评估脚本")
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"], help="按难度筛选")
    parser.add_argument("--limit", type=int, help="限制评估问题数量")
    parser.add_argument("--pace-sec", type=float, default=0.0, help="题间等待秒数（防中转 429 限流）")
    args = parser.parse_args()

    asyncio.run(run_evaluation(difficulty=args.difficulty, limit=args.limit, pace_sec=args.pace_sec))
