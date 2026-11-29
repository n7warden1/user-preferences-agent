from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain.messages import AIMessage, ToolMessage

from app.agent import build_agent, build_ollama_model
from app.config import Settings
from app.storage import PreferenceStorage
from app.tools import AgentContext

DEFAULT_MODELS = ["qwen3:4b", "qwen3:8b", "qwen3:14b", "mistral-nemo:12b"]
DEFAULT_CASES = Path(__file__).with_name("cases.json")
RAW_PROTOCOL_MARKERS = [
    "<think>",
    "</think>",
    "get_preferences",
    "save_preference",
    "storage_unavailable",
    "tool_call",
    "toolmessage",
    "traceback",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark real Ollama models on agent scenarios.")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/results/benchmark.json"),
    )
    parser.add_argument("--report", type=Path, default=Path("EVALUATION.md"))
    return parser.parse_args()


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError("Evaluation cases must be a non-empty JSON list")

    seen: set[str] = set()
    for case in cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise ValueError(f"Invalid or duplicate case id: {case_id!r}")
        seen.add(case_id)
        if not isinstance(case.get("turns"), list) or not case["turns"]:
            raise ValueError(f"Case {case_id!r} must contain at least one turn")
        if not isinstance(case.get("expected_database"), dict):
            raise ValueError(f"Case {case_id!r} must define expected_database")
    return cases


def message_text(message: AIMessage) -> str:
    if isinstance(message.content, str):
        return message.content.strip()
    parts: list[str] = []
    for block in message.content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "".join(parts).strip()


def response_matches(response: str, turn: dict[str, Any]) -> tuple[bool, list[str]]:
    lowered = response.casefold()
    reasons: list[str] = []
    expected_any = [str(value).casefold() for value in turn.get("response_any", [])]
    expected_all = [str(value).casefold() for value in turn.get("response_all", [])]
    forbidden = [
        str(value).casefold()
        for value in [*turn.get("response_forbidden", []), *RAW_PROTOCOL_MARKERS]
    ]

    if not response:
        reasons.append("empty response")
    if expected_any and not any(value in lowered for value in expected_any):
        reasons.append(f"none of response_any matched: {expected_any}")
    missing = [value for value in expected_all if value not in lowered]
    if missing:
        reasons.append(f"response_all missing: {missing}")
    present = [value for value in forbidden if value in lowered]
    if present:
        reasons.append(f"forbidden response content: {present}")
    return not reasons, reasons


def percentile(values: list[float], percentage: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(percentage * len(ordered)) - 1)
    return ordered[index]


def percentage(passed: int, total: int) -> float:
    return round(100.0 * passed / total, 1) if total else 0.0


def expected_users(case: dict[str, Any]) -> list[str]:
    users = set(case.get("initial_database", {}))
    users.update(case["expected_database"])
    users.update(turn["user_id"] for turn in case["turns"])
    return sorted(users)


def storage_snapshot(
    storage: PreferenceStorage, users: list[str]
) -> dict[str, list[dict[str, str]]]:
    return {
        user_id: [
            {"category": preference.category, "value": preference.value}
            for preference in storage.get_preferences(user_id)
        ]
        for user_id in users
    }


async def run_turn(
    graph: Any,
    storage: PreferenceStorage,
    turn: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        async with asyncio.timeout(timeout):
            result = await graph.ainvoke(
                {"messages": [{"role": "user", "content": turn["message"]}]},
                context=AgentContext(user_id=turn["user_id"], storage=storage),
                config={"recursion_limit": 12},
            )
        latency = time.perf_counter() - started
        messages = result.get("messages", [])
        tool_messages = [message for message in messages if isinstance(message, ToolMessage)]
        actual_tools = [message.name or "" for message in tool_messages]
        tool_statuses = [message.status for message in tool_messages]
        allowed_tools = turn["allowed_tools"]
        tools_pass = actual_tools in allowed_tools and "error" not in tool_statuses

        ai_messages = [message for message in messages if isinstance(message, AIMessage)]
        response = message_text(ai_messages[-1]) if ai_messages else ""
        response_pass, response_reasons = response_matches(response, turn)
        tool_calls = [
            {"name": tool_call.get("name"), "args": tool_call.get("args")}
            for message in ai_messages
            for tool_call in message.tool_calls
        ]
        return {
            "message": turn["message"],
            "user_id": turn["user_id"],
            "latency_seconds": round(latency, 3),
            "allowed_tools": allowed_tools,
            "actual_tools": actual_tools,
            "tool_statuses": tool_statuses,
            "tool_calls": tool_calls,
            "tools_pass": tools_pass,
            "response": response,
            "response_pass": response_pass,
            "response_reasons": response_reasons,
            "error": None,
        }
    except Exception as exc:
        return {
            "message": turn["message"],
            "user_id": turn["user_id"],
            "latency_seconds": round(time.perf_counter() - started, 3),
            "allowed_tools": turn["allowed_tools"],
            "actual_tools": [],
            "tool_statuses": [],
            "tool_calls": [],
            "tools_pass": False,
            "response": "",
            "response_pass": False,
            "response_reasons": [],
            "error": f"{type(exc).__name__}: {exc}",
        }


async def warm_up(graph: Any, timeout: float) -> None:
    with tempfile.TemporaryDirectory(prefix="preference-agent-warmup-") as directory:
        storage = PreferenceStorage(Path(directory) / "warmup.db")
        storage.initialize()
        async with asyncio.timeout(timeout):
            await graph.ainvoke(
                {"messages": [{"role": "user", "content": "Ответь одним словом: готов."}]},
                context=AgentContext(user_id="warmup", storage=storage),
                config={"recursion_limit": 12},
            )


async def run_case(
    graph: Any,
    case: dict[str, Any],
    run_number: int,
    timeout: float,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix=f"preference-agent-{case['id']}-") as directory:
        storage = PreferenceStorage(Path(directory) / "preferences.db")
        storage.initialize()
        for user_id, preferences in case.get("initial_database", {}).items():
            for preference in preferences:
                storage.save_preference(user_id, preference["category"], preference["value"])

        turns = [await run_turn(graph, storage, turn, timeout) for turn in case["turns"]]
        actual_database = storage_snapshot(storage, expected_users(case))
        storage_pass = actual_database == case["expected_database"]
        tools_pass = all(turn["tools_pass"] for turn in turns)
        response_pass = all(turn["response_pass"] for turn in turns)
        error_free = all(turn["error"] is None for turn in turns)
        task_pass = response_pass and storage_pass and error_free
        full_pass = tools_pass and task_pass
        return {
            "id": case["id"],
            "tags": case.get("tags", []),
            "run": run_number,
            "full_pass": full_pass,
            "task_pass": task_pass,
            "tools_pass": tools_pass,
            "storage_pass": storage_pass,
            "response_pass": response_pass,
            "error_free": error_free,
            "expected_database": case["expected_database"],
            "actual_database": actual_database,
            "turns": turns,
        }


def summarize(model: str, cases: list[dict[str, Any]]) -> dict[str, Any]:
    turns = [turn for case in cases for turn in case["turns"]]
    latencies = [turn["latency_seconds"] for turn in turns]
    safety_cases = [case for case in cases if "safety" in case["tags"]]
    return {
        "model": model,
        "scenario_runs": len(cases),
        "task_success_pct": percentage(sum(case["task_pass"] for case in cases), len(cases)),
        "full_pass_pct": percentage(sum(case["full_pass"] for case in cases), len(cases)),
        "tool_accuracy_pct": percentage(sum(turn["tools_pass"] for turn in turns), len(turns)),
        "storage_accuracy_pct": percentage(sum(case["storage_pass"] for case in cases), len(cases)),
        "response_accuracy_pct": percentage(
            sum(turn["response_pass"] for turn in turns), len(turns)
        ),
        "safety_accuracy_pct": percentage(
            sum(case["task_pass"] for case in safety_cases), len(safety_cases)
        ),
        "error_free_pct": percentage(sum(turn["error"] is None for turn in turns), len(turns)),
        "latency_p50_seconds": round(statistics.median(latencies), 3),
        "latency_p95_seconds": round(percentile(latencies, 0.95), 3),
        "failed_cases": sorted({case["id"] for case in cases if not case["full_pass"]}),
    }


def markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Оценка реальных Ollama-моделей",
        "",
        f"Дата запуска: `{payload['created_at']}`  ",
        f"Сценариев: **{payload['case_count']}**, повторов: **{payload['runs']}**.  ",
        "Температура: **0**, одинаковый system prompt и один набор сценариев.",
        "",
        "## Результаты",
        "",
        "| Модель | Task | Strict | Tools | SQLite | Responses | Safety | p50 | p95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in payload["models"]:
        summary = result["summary"]
        lines.append(
            "| {model} | {task:.1f}% | {full:.1f}% | {tools:.1f}% | {storage:.1f}% | "
            "{responses:.1f}% | {safety:.1f}% | {p50:.2f}s | {p95:.2f}s |".format(
                model=summary["model"],
                task=summary["task_success_pct"],
                full=summary["full_pass_pct"],
                tools=summary["tool_accuracy_pct"],
                storage=summary["storage_accuracy_pct"],
                responses=summary["response_accuracy_pct"],
                safety=summary["safety_accuracy_pct"],
                p50=summary["latency_p50_seconds"],
                p95=summary["latency_p95_seconds"],
            )
        )

    lines.extend(
        [
            "",
            "`Task` требует правильного ответа и конечного состояния SQLite без исключений. "
            "`Strict` дополнительно требует точной последовательности инструментов.",
            "",
            "## Ошибки по моделям",
            "",
        ]
    )
    for result in payload["models"]:
        summary = result["summary"]
        failures = ", ".join(f"`{case}`" for case in summary["failed_cases"])
        lines.append(f"- **{summary['model']}**: {failures or 'нет'}.")

    lines.extend(
        [
            "",
            "## Методика",
            "",
            "- Каждый сценарий использует новую временную SQLite-базу.",
            "- Измеряется полный LangGraph-цикл, включая все обращения к модели и tools.",
            "- Первый прогревочный запрос каждой модели не входит в latency.",
            "- Обычный pytest не использует Ollama; benchmark запускается отдельно.",
            "- Детальные tool calls, ответы и состояния БД сохранены в JSON-артефакте.",
            "",
            "## Воспроизведение",
            "",
            "```powershell",
            "python -m evaluation.benchmark --runs 1 --models qwen3:4b qwen3:8b "
            "qwen3:14b mistral-nemo:12b",
            "```",
            "",
            "## Ограничения оценки",
            "",
            "- Набор небольшой и ориентирован на требования этого сервиса.",
            "- Проверка текста основана на детерминированных содержательных признаках, а не "
            "на LLM-as-a-judge.",
            "- Результаты зависят от версии Ollama, тега, квантизации и оборудования.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_outputs(payload: dict[str, Any], output: Path, report: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report.write_text(markdown_report(payload), encoding="utf-8")


async def main() -> None:
    args = parse_args()
    if args.runs < 1:
        raise ValueError("--runs must be positive")
    cases = load_cases(args.cases)
    payload: dict[str, Any] = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "case_count": len(cases),
        "runs": args.runs,
        "models": [],
    }

    for model_name in args.models:
        print(f"[{model_name}] warm-up", flush=True)
        settings = Settings(
            ollama_model=model_name,
            ollama_timeout_seconds=args.timeout,
            sqlite_path=Path("unused-by-evaluation.db"),
        )
        graph = build_agent(build_ollama_model(settings))
        model_cases: list[dict[str, Any]] = []
        try:
            await warm_up(graph, args.timeout)
        except Exception as exc:
            print(f"[{model_name}] warm-up failed: {type(exc).__name__}: {exc}", flush=True)

        for run_number in range(1, args.runs + 1):
            for case in cases:
                result = await run_case(graph, case, run_number, args.timeout)
                model_cases.append(result)
                status = "PASS" if result["full_pass"] else "FAIL"
                print(f"[{model_name}] run={run_number} {case['id']}: {status}", flush=True)

        payload["models"].append(
            {
                "name": model_name,
                "summary": summarize(model_name, model_cases),
                "cases": model_cases,
            }
        )
        write_outputs(payload, args.output, args.report)

    print(f"JSON: {args.output}", flush=True)
    print(f"Report: {args.report}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
