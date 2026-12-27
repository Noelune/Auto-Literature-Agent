"""
archive_agent.py — 归档 Agent

职责：将解析后的结构化数据格式化排版为美观的 Markdown 报告，保存到 outputs/ 目录。
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
from datetime import datetime
from typing import Optional

# ---------------------------------------------------------------------------
# Logging 配置（独立 Handler）
# ---------------------------------------------------------------------------
_log_format = "[Archive Agent] %(asctime)s - %(levelname)s - %(message)s"
_log_datefmt = "%Y-%m-%d %H:%M:%S"

logger = logging.getLogger("Archive Agent")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter(_log_format, _log_datefmt))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


# ---------------------------------------------------------------------------
# Markdown 报告生成
# ---------------------------------------------------------------------------

def _escape_markdown(value: object, table_cell: bool = False) -> str:
    text = str(value)
    for character in ("\\", "`", "*", "_", "[", "]", "|", "#", ">"):
        text = text.replace(character, f"\\{character}")
    if table_cell:
        text = text.replace("\r\n", "<br>").replace("\n", "<br>")
    return text


def _escape_url(value: object) -> str:
    return str(value).replace("\\", "%5C").replace(" ", "%20").replace(")", "%29")


def _arxiv_id(url: str) -> str:
    if "/abs/" not in url:
        return ""
    return url.split("/abs/", 1)[1].split("?", 1)[0].strip()


def _existing_report_contains(filepath: str, value: str) -> bool:
    if not value or not os.path.exists(filepath):
        return False
    try:
        with open(filepath, "r", encoding="utf-8") as report_file:
            return value in report_file.read()
    except (OSError, UnicodeError):
        return False


def _report_filepath(
    output_dir: str,
    safe_title: str,
    arxiv_url: str,
    content_signature: str,
) -> str:
    base_path = os.path.join(output_dir, f"{safe_title}.md")
    if not os.path.exists(base_path):
        return base_path
    if _existing_report_contains(base_path, arxiv_url):
        return base_path

    suffix_source = _arxiv_id(arxiv_url) or content_signature
    suffix = _sanitize_filename(suffix_source, max_len=32)
    candidate = os.path.join(output_dir, f"{safe_title}-{suffix}.md")
    counter = 2
    while os.path.exists(candidate):
        if _existing_report_contains(candidate, arxiv_url):
            return candidate
        candidate = os.path.join(output_dir, f"{safe_title}-{suffix}-{counter}.md")
        counter += 1
    return candidate


def _atomic_write(filepath: str, content: str) -> None:
    directory = os.path.dirname(filepath) or "."
    file_descriptor, temporary_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(filepath)}.",
        suffix=".tmp",
        dir=directory,
    )
    try:
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as report_file:
            report_file.write(content)
        os.replace(temporary_path, filepath)
    except Exception:
        try:
            os.unlink(temporary_path)
        except FileNotFoundError:
            pass
        raise

def _sanitize_filename(title: str, max_len: int = 80) -> str:
    """将论文标题转为安全的文件名。"""
    # 只保留字母数字和基本标点
    safe = "".join(c if c.isalnum() or c in " _-." else " " for c in title)
    safe = " ".join(safe.split())  # 合并连续空格
    return safe[:max_len].rstrip(" .-") or "untitled"


def generate_report(
    paper_meta: dict,
    extracted_data: dict,
    pdf_path: Optional[str] = None,
    output_dir: str = "outputs",
) -> Optional[str]:
    """生成美观的 Markdown 报告并保存到 outputs/ 目录。

    Args:
        paper_meta:  论文元数据（title, authors, abstract, category, arxiv_url）。
        extracted_data: parse_agent 提取的结构化数据（innovation,
                       synthesis_conditions, performance_metrics）。
        pdf_path:    本地 PDF 文件路径（可选）。
        output_dir:  输出目录，默认 "outputs"。

    Returns:
        生成的 .md 文件路径，失败返回 None。
    """
    if not isinstance(paper_meta, dict) or not isinstance(extracted_data, dict):
        logger.error("❌  报告输入必须是对象")
        return None

    title = str(paper_meta.get("title") or "Untitled").strip()
    safe_title = _sanitize_filename(title)
    output_dir = os.fspath(output_dir).strip()
    if not output_dir or "\x00" in output_dir:
        logger.error("❌  输出目录无效: %s", output_dir)
        return None

    try:
        os.makedirs(output_dir, exist_ok=True)
        if not os.path.isdir(output_dir):
            logger.error("❌  输出路径不是目录: %s", output_dir)
            return None
    except (OSError, ValueError) as exc:
        logger.error("❌  输出目录创建失败: %s", str(exc))
        return None

    # ---------- 组装 Markdown ----------
    md = ""

    # 标题区
    md += f"# {_escape_markdown(title)}\n\n"
    md += "> 📄 **AI 自动生成报告** ·  "
    md += f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    md += "---\n\n"

    # 一、论文元数据
    authors = str(paper_meta.get("authors") or "N/A")
    category = str(paper_meta.get("category") or "N/A")
    arxiv_url = str(paper_meta.get("arxiv_url") or "").strip()
    abstract = str(paper_meta.get("abstract") or "N/A").strip()

    md += "## 📋 论文元数据\n\n"
    md += "| 字段 | 内容 |\n"
    md += "|------|------|\n"
    md += f"| **标题** | {_escape_markdown(title, table_cell=True)} |\n"
    md += f"| **作者** | {_escape_markdown(authors, table_cell=True)} |\n"
    md += f"| **分类** | `{_escape_markdown(category)}` |\n"
    if arxiv_url:
        arxiv_id = arxiv_url.split("/abs/")[-1] if "/abs/" in arxiv_url else arxiv_url
        md += f"| **ArXiv** | [{_escape_markdown(arxiv_id)}]({_escape_url(arxiv_url)}) |\n"
    if pdf_path:
        md += f"| **本地 PDF** | `{_escape_markdown(os.path.normpath(pdf_path))}` |\n"
    md += "\n"

    # 二、研究摘要
    md += "## 📝 研究摘要\n\n"
    md += f"{_escape_markdown(abstract)}\n\n"

    # 三、AI 提取信息
    md += "## 🔬 AI 信息提取结果\n\n"

    # 3.1 核心创新点
    innovation = extracted_data.get("innovation")
    if innovation and str(innovation).strip().lower() not in ("n/a", "null", ""):
        md += "### 💡 核心创新点\n\n"
        md += f"> {_escape_markdown(innovation)}\n\n"

    # 3.2 合成/制备条件
    synthesis = extracted_data.get("synthesis_conditions")
    if synthesis and str(synthesis).strip().lower() not in ("n/a", "null", ""):
        md += "### ⚗️ 合成 / 制备条件\n\n"
        md += f"{_escape_markdown(synthesis)}\n\n"

    # 3.3 关键性能指标
    metrics = extracted_data.get("performance_metrics", [])
    if metrics and isinstance(metrics, list):
        md += "### 📊 关键性能指标\n\n"
        md += "| 指标 | 数值 | 单位 |\n"
        md += "|------|------|------|\n"
        for index, metric_data in enumerate(metrics):
            if not isinstance(metric_data, dict):
                logger.warning("⚠️  跳过无效性能指标 #%d", index + 1)
                continue
            metric = str(metric_data.get("metric") or "").strip()
            value = metric_data.get("value")
            unit = str(metric_data.get("unit") or "").strip()
            value_str = str(value) if value is not None else "—"
            md += (
                f"| {_escape_markdown(metric, table_cell=True)} | "
                f"{_escape_markdown(value_str, table_cell=True)} | "
                f"{_escape_markdown(unit, table_cell=True)} |\n"
            )
        md += "\n"

    # 原始 JSON 附件
    md += "---\n\n"
    md += "### 📎 附录：原始提取数据\n\n"
    formatted_json = json.dumps(extracted_data, ensure_ascii=False, indent=2)
    escaped_json = formatted_json.replace("```", "\\`\\`\\`")
    md += f"````json\n{escaped_json}\n````\n\n"

    # 页脚
    md += "---\n"
    md += f"*🕒 报告生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  "
    md += "由 AI Agent 系统自动生成*\n"

    content_signature = hashlib.sha256(
        json.dumps(
            {"paper_meta": paper_meta, "extracted_data": extracted_data},
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:12]
    filepath = _report_filepath(output_dir, safe_title, arxiv_url, content_signature)

    try:
        _atomic_write(filepath, md)
        logger.info("✅  Markdown 报告已生成: %s", filepath)
        return filepath
    except (OSError, UnicodeError) as exc:
        logger.error("❌  写入报告失败: %s", str(exc))
        return None


# ---------------------------------------------------------------------------
# CLI 入口（独立使用时）
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Archive Agent — 结构化数据 → Markdown 报告",
    )
    parser.add_argument("--input", "-i", type=str, required=True,
                        help="parse_agent 输出的 JSON 文件路径")
    parser.add_argument("--output-dir", "-o", type=str, default="outputs",
                        help="报告输出目录（默认: outputs）")
    parser.add_argument("--pdf-path", type=str, default=None,
                        help="PDF 文件路径（可选）")
    args = parser.parse_args()

    try:
        with open(args.input, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        logger.error("❌  读取 JSON 失败: %s", str(exc))
        sys.exit(1)

    # 兼容单篇 / 批量结果
    has_failures = False
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                logger.warning("⚠️  跳过非对象数据项")
                has_failures = True
                continue
            if "error" in item:
                logger.warning("⚠️  跳过 %s: %s", item.get("file", "unknown"), item["error"])
                has_failures = True
                continue
            meta = _extract_meta_from_item(item)
            if not generate_report(meta, item, pdf_path=args.pdf_path, output_dir=args.output_dir):
                has_failures = True
    else:
        if not isinstance(data, dict):
            logger.error("❌  JSON 根节点必须是对象或数组")
            sys.exit(1)
        if "error" in data:
            logger.error("❌  数据中包含错误: %s", data["error"])
            sys.exit(1)
        if not generate_report(data, data, pdf_path=args.pdf_path, output_dir=args.output_dir):
            has_failures = True

    if has_failures:
        sys.exit(1)

    logger.info("🎉  All done!")


def _extract_meta_from_item(item: dict) -> dict:
    """从 parse_agent 输出的 item 中提取元数据（缺失字段使用占位符）。"""
    title = item.get("file", "Untitled")
    # 尝试从文件名反推标题：移除 arXiv ID 前缀和扩展名
    if title.endswith(".pdf"):
        title = title[:-4]
    # 移除 arXiv ID 前缀，如 "2604.12345v1."
    parts = title.split(".", 2)
    if len(parts) >= 3 and parts[0].isdigit() and len(parts[0]) == 4:
        title = parts[2].replace("_", " ")
    title = title.strip() or "Unknown Paper"
    return {
        "title": title,
        "authors": item.get("authors", "N/A"),
        "abstract": item.get("abstract", "N/A"),
        "category": item.get("category", "N/A"),
        "arxiv_url": item.get("arxiv_url", ""),
    }


if __name__ == "__main__":
    main()
