"""
search_agent.py — 检索 Agent

职责：接收学术关键词 → 调用 ArXiv API → 获取最新论文元数据 → 下载 PDF 到本地
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import logging
import os
import shutil
import sys
import tempfile
import time
from typing import Any, List, Optional
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

try:
    import arxiv
except ImportError:
    arxiv = None

# ---------------------------------------------------------------------------
# Logging 配置（独立 Handler，避免被主调度器重复配置）
# ---------------------------------------------------------------------------
_log_format = "[Search Agent] %(asctime)s - %(levelname)s - %(message)s"
_log_datefmt = "%Y-%m-%d %H:%M:%S"

logger = logging.getLogger("Search Agent")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter(_log_format, _log_datefmt))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


# ---------------------------------------------------------------------------
# 核心函数
# ---------------------------------------------------------------------------

DOWNLOAD_TIMEOUT_SECONDS = 30
DOWNLOAD_RETRIES = 3


def _require_arxiv() -> Any:
    global arxiv
    if arxiv is None:
        try:
            arxiv = importlib.import_module("arxiv")
        except ImportError as exc:
            message = "缺少可选依赖 arxiv，请先安装 requirements.txt 中的依赖"
            logger.error("❌  %s", message)
            raise RuntimeError(message) from exc
    return arxiv


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("必须是整数") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("必须是正整数")
    return parsed


def _query_arg(value: str) -> str:
    query = value.strip()
    if not query:
        raise argparse.ArgumentTypeError("查询内容不能为空")
    return query


def _directory_arg(value: str) -> str:
    path = os.fspath(value).strip()
    if not path:
        raise argparse.ArgumentTypeError("目录路径不能为空")
    if "\x00" in path:
        raise argparse.ArgumentTypeError("目录路径包含非法字符")
    return path


def _result_key(result: arxiv.Result) -> str:
    identifier = getattr(result, "entry_id", None) or getattr(result, "pdf_url", None)
    return str(identifier) if identifier else f"object:{id(result)}"


def _sanitize_filename(filename: str, max_len: int = 180) -> str:
    base = os.path.basename(os.fspath(filename))
    safe = "".join(c if c.isalnum() or c in " _-." else "_" for c in base)
    safe = " ".join(safe.split()).strip(" .")
    if not safe:
        safe = "paper"
    if not safe.lower().endswith(".pdf"):
        safe += ".pdf"
    if len(safe) > max_len:
        stem, extension = os.path.splitext(safe)
        safe = f"{stem[:max_len - len(extension)].rstrip(' ._-')}{extension}"
    return safe or "paper.pdf"


def _paper_filename(result: arxiv.Result) -> str:
    get_short_id = getattr(result, "get_short_id", None)
    if callable(get_short_id):
        candidate = get_short_id()
    else:
        source = str(getattr(result, "entry_id", "") or getattr(result, "pdf_url", ""))
        candidate = urllib_parse.urlparse(source).path.rstrip("/").split("/")[-1]
    return _sanitize_filename(candidate or "paper")

def search_papers(query: str, max_results: int = 1) -> List[arxiv.Result]:
    """在 ArXiv 中搜索与关键词匹配的最新论文。

    Args:
        query: 学术关键词，例如 "photocatalytic materials water treatment"。
        max_results: 返回的最大论文数，默认 1。

    Returns:
        arxiv.Result 对象列表。
    """
    query = _query_arg(query)
    if isinstance(max_results, bool) or not isinstance(max_results, int) or max_results <= 0:
        raise ValueError("max_results 必须是正整数")

    arxiv_module = _require_arxiv()
    search = arxiv_module.Search(
        query=f"all:{query}",
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )

    client_kwargs = {
        "page_size": 100,
        "delay_seconds": 3,
        "num_retries": 5,
    }
    try:
        if "timeout" in inspect.signature(arxiv_module.Client).parameters:
            client_kwargs["timeout"] = DOWNLOAD_TIMEOUT_SECONDS
    except (TypeError, ValueError):
        pass
    client = arxiv_module.Client(**client_kwargs)

    logger.info('🔍  Searching ArXiv for: "%s"', query)
    results: List[arxiv.Result] = []
    seen = set()

    try:
        for r in client.results(search):
            key = _result_key(r)
            if key in seen:
                continue
            seen.add(key)
            results.append(r)
            if len(results) >= max_results:
                break
    except Exception as exc:
        logger.error("❌  ArXiv API 调用失败: %s", str(exc))
        raise

    logger.info("✅  Found %d paper(s)", len(results))
    return results


def format_paper_info(result: arxiv.Result) -> str:
    """将论文元数据格式化为可读字符串。"""
    title = result.title.replace("\n", " ").strip()
    authors = ", ".join(a.name for a in result.authors)
    abstract = result.summary.replace("\n", " ").strip()

    lines = [
        f"📄  Title   : {title}",
        f"👥  Authors : {authors}",
        f"📂  Category: {result.primary_category}",
        f"🔗  ArXiv  : {result.entry_id}",
        f"📝  Abstract: {abstract[:300]}...",
    ]
    return "\n".join(lines)


def download_pdf(result: arxiv.Result, output_dir: str = "pdfs") -> Optional[str]:
    """下载论文 PDF 到本地目录。

    Args:
        result: arxiv.Result 对象。
        output_dir: PDF 存储目录，默认为 "pdfs"。

    Returns:
        本地 PDF 路径，失败则返回 None。
    """
    output_dir = _directory_arg(output_dir)
    try:
        os.makedirs(output_dir, exist_ok=True)
    except (OSError, ValueError) as exc:
        logger.error("❌  PDF 目录创建失败 [%s]: %s", output_dir, str(exc))
        return None

    pdf_url = result.pdf_url
    if not pdf_url:
        logger.warning("⚠️  该论文无可用 PDF 链接")
        return None

    filename = _paper_filename(result)
    output_root = os.path.realpath(output_dir)
    filepath = os.path.realpath(os.path.join(output_root, filename))
    try:
        if os.path.commonpath([output_root, filepath]) != output_root:
            logger.error("❌  非法 PDF 文件路径: %s", filename)
            return None
    except ValueError:
        logger.error("❌  无法校验 PDF 文件路径: %s", filename)
        return None

    logger.info('⬇   Downloading PDF: %s', pdf_url)
    for attempt in range(1, DOWNLOAD_RETRIES + 1):
        temporary_path = None
        try:
            file_descriptor, temporary_path = tempfile.mkstemp(
                prefix=f".{os.path.splitext(filename)[0]}.",
                suffix=".part",
                dir=output_root,
            )
            with os.fdopen(file_descriptor, "wb") as output_file:
                with urllib_request.urlopen(pdf_url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
                    shutil.copyfileobj(response, output_file)
            os.replace(temporary_path, filepath)
            logger.info("✅  PDF saved to: %s", filepath)
            return filepath
        except (urllib_error.URLError, TimeoutError, OSError) as exc:
            if temporary_path:
                try:
                    os.unlink(temporary_path)
                except FileNotFoundError:
                    pass
            logger.warning(
                "⚠️  PDF 下载失败（第 %d/%d 次）: %s",
                attempt,
                DOWNLOAD_RETRIES,
                str(exc),
            )
            if attempt < DOWNLOAD_RETRIES:
                time.sleep(min(2 ** (attempt - 1), 4))
            else:
                logger.error("❌  PDF 下载最终失败: %s", pdf_url)
    return None


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Search Agent — 检索 ArXiv 论文并下载 PDF",
    )
    parser.add_argument(
        "-q", "--query",
        type=_query_arg,
        required=True,
        help='学术关键词，例如 "photocatalytic materials water treatment"',
    )
    parser.add_argument(
        "-n", "--num-results",
        type=_positive_int,
        default=1,
        help="返回的论文数量（默认: 1）",
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=_directory_arg,
        default="pdfs",
        help="PDF 下载目录（默认: pdfs）",
    )
    args = parser.parse_args()

    # Step 1: 搜索论文
    papers = search_papers(query=args.query, max_results=args.num_results)

    if not papers:
        logger.warning("⚠️  未找到任何匹配论文，退出。")
        sys.exit(1)

    # Step 2: 打印元数据 & 下载 PDF
    failed_downloads = 0
    for i, paper in enumerate(papers, 1):
        logger.info("=" * 60)
        logger.info("Paper #%d", i)
        logger.info("=" * 60)
        for line in format_paper_info(paper).split("\n"):
            logger.info(line)

        logger.info("-" * 60)
        if not download_pdf(paper, output_dir=args.output_dir):
            failed_downloads += 1
        logger.info("")

    if failed_downloads:
        logger.error("❌  %d 个 PDF 下载失败", failed_downloads)
        sys.exit(1)

    logger.info("🎉  All done!")


if __name__ == "__main__":
    main()
