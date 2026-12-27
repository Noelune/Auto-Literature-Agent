import contextlib
import io
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _ArxivResult:
    pass


class _ArxivSearch:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _ArxivClient:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def results(self, _search):
        return iter(())


arxiv_stub = types.ModuleType("arxiv")
arxiv_stub.Result = _ArxivResult
arxiv_stub.Search = _ArxivSearch
arxiv_stub.Client = _ArxivClient
arxiv_stub.SortCriterion = SimpleNamespace(SubmittedDate="submitted")
arxiv_stub.SortOrder = SimpleNamespace(Descending="descending")

pdfplumber_stub = types.ModuleType("pdfplumber")
pdfplumber_stub.open = Mock(name="pdfplumber.open")


class _OpenAI:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


openai_stub = types.ModuleType("openai")
openai_stub.OpenAI = _OpenAI

dotenv_stub = types.ModuleType("dotenv")
dotenv_stub.load_dotenv = lambda: False

sys.modules["arxiv"] = arxiv_stub
sys.modules["pdfplumber"] = pdfplumber_stub
sys.modules["openai"] = openai_stub
sys.modules["dotenv"] = dotenv_stub

import archive_agent
import main
import parse_agent
import search_agent


class _FakePage:
    def __init__(self, text=None, error=None):
        self.text = text
        self.error = error

    def extract_text(self):
        if self.error:
            raise self.error
        return self.text


class _FakePdf:
    def __init__(self, pages):
        self.pages = pages

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False


class _CliTestMixin:
    def _assert_cli_exit(self, module, argv, expected_code):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with patch.object(sys, "argv", [module.__name__ + ".py", *argv]):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as raised:
                    module.main()
        self.assertEqual(raised.exception.code, expected_code)


class TestSearchAgent(unittest.TestCase):
    def test_format_paper_info_keeps_core_metadata(self):
        result = SimpleNamespace(
            title="A\nPaper",
            authors=[SimpleNamespace(name="Ada Author")],
            primary_category="cs.AI",
            entry_id="https://arxiv.org/abs/1",
            summary="A useful abstract.",
        )

        formatted = search_agent.format_paper_info(result)

        self.assertIn("Title   : A Paper", formatted)
        self.assertIn("Authors : Ada Author", formatted)
        self.assertIn("Category: cs.AI", formatted)

    def test_search_strips_query_before_constructing_arxiv_search(self):
        result = SimpleNamespace()
        client = Mock()
        client.results.return_value = iter([result])

        with patch.object(search_agent.arxiv, "Search") as search_cls, patch.object(
            search_agent.arxiv, "Client", return_value=client
        ):
            papers = search_agent.search_papers("  quantum materials  ")

        self.assertEqual(papers, [result])
        self.assertEqual(search_cls.call_args.kwargs["query"], "all:quantum materials")

    def test_search_rejects_nonpositive_result_limit(self):
        with self.assertRaises(ValueError):
            search_agent.search_papers("paper", max_results=0)

    def test_search_returns_empty_list_for_empty_api_result(self):
        client = Mock()
        client.results.return_value = iter(())
        with patch.object(search_agent.arxiv, "Client", return_value=client):
            papers = search_agent.search_papers("paper")

        self.assertEqual(papers, [])

    def test_search_cli_empty_result_is_nonzero(self):
        with patch.object(search_agent, "search_papers", return_value=[]), patch.object(
            sys, "argv", ["search_agent.py", "-q", "paper"]
        ):
            with self.assertRaises(SystemExit) as raised:
                search_agent.main()

        self.assertEqual(raised.exception.code, 1)

    def test_search_deduplicates_and_honors_result_limit(self):
        first = SimpleNamespace(entry_id="id-1")
        duplicate = SimpleNamespace(entry_id="id-1")
        second = SimpleNamespace(entry_id="id-2")
        client = Mock()
        client.results.return_value = iter([first, duplicate, second])

        with patch.object(search_agent.arxiv, "Client", return_value=client):
            papers = search_agent.search_papers("paper", max_results=2)

        self.assertEqual(papers, [first, second])

    def test_download_pdf_sanitizes_filename_and_uses_timeout(self):
        result = SimpleNamespace(
            entry_id="https://arxiv.org/abs/../unsafe/id",
            pdf_url="https://example.invalid/paper.pdf",
        )
        response = io.BytesIO(b"pdf-bytes")
        response.__enter__ = lambda: response
        response.__exit__ = lambda exc_type, exc_value, traceback: False
        with tempfile.TemporaryDirectory() as output_dir, patch.object(
            search_agent.urllib_request, "urlopen", return_value=response
        ) as urlopen:
            filepath = search_agent.download_pdf(result, output_dir=output_dir)
            content = Path(filepath).read_bytes()

        self.assertEqual(Path(filepath).parent, Path(output_dir).resolve())
        self.assertNotIn("..", Path(filepath).name)
        self.assertEqual(content, b"pdf-bytes")
        self.assertEqual(urlopen.call_args.kwargs["timeout"], search_agent.DOWNLOAD_TIMEOUT_SECONDS)

    def test_search_cli_download_failure_is_nonzero(self):
        paper = SimpleNamespace(
            title="Paper",
            authors=[],
            primary_category="cs.AI",
            entry_id="https://arxiv.org/abs/1",
            summary="Abstract",
        )
        with patch.object(search_agent, "search_papers", return_value=[paper]), patch.object(
            search_agent, "download_pdf", return_value=None
        ):
            with patch.object(sys, "argv", ["search_agent.py", "-q", "paper"]):
                with self.assertRaises(SystemExit) as raised:
                    search_agent.main()

        self.assertEqual(raised.exception.code, 1)


class TestParseAgent(unittest.TestCase):
    def test_read_pdf_extracts_and_limits_text(self):
        fake_pdf = _FakePdf([_FakePage("first page."), _FakePage("second page.")])
        with patch.object(parse_agent.pdfplumber, "open", return_value=fake_pdf):
            text = parse_agent.read_pdf("paper.pdf", max_chars=12)

        self.assertLessEqual(len(text), 12)
        self.assertTrue(text.startswith("first page."))

    def test_read_pdf_truncation_keeps_tail_boundary(self):
        fake_pdf = _FakePdf([_FakePage("HEAD " + ("middle " * 30) + "TAIL")])
        with patch.object(parse_agent.pdfplumber, "open", return_value=fake_pdf):
            text = parse_agent.read_pdf("paper.pdf", max_chars=80)

        self.assertLessEqual(len(text), 80)
        self.assertIn("HEAD", text)
        self.assertIn("TAIL", text)

    def test_read_pdf_continues_after_a_bad_page(self):
        fake_pdf = _FakePdf(
            [_FakePage(error=ValueError("bad page")), _FakePage("usable page.")]
        )
        with patch.object(parse_agent.pdfplumber, "open", return_value=fake_pdf):
            text = parse_agent.read_pdf("paper.pdf")

        self.assertIn("usable page.", text)

    def test_read_pdf_corrupt_document_returns_none(self):
        with patch.object(parse_agent.pdfplumber, "open", side_effect=ValueError("corrupt PDF")):
            text = parse_agent.read_pdf("corrupt.pdf")

        self.assertIsNone(text)

    def test_read_pdf_rejects_nonpositive_max_chars(self):
        with patch.object(parse_agent.pdfplumber, "open", return_value=_FakePdf([])):
            with self.assertRaises(ValueError):
                parse_agent.read_pdf("paper.pdf", max_chars=0)

    def test_parse_json_response_accepts_json_code_block(self):
        parsed = parse_agent.parse_json_response(
            "```json\n{\"innovation\": \"clear\", "
            "\"synthesis_conditions\": null, \"performance_metrics\": []}\n```"
        )

        self.assertEqual(parsed["innovation"], "clear")
        self.assertEqual(parsed["performance_metrics"], [])

    def test_parse_json_response_rejects_missing_required_fields(self):
        parsed = parse_agent.parse_json_response('{"innovation": "only one field"}')

        self.assertIn("error", parsed)

    def test_call_llm_does_not_retry_permanent_errors(self):
        class PermanentError(Exception):
            pass

        create = Mock(side_effect=PermanentError("invalid request"))
        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        with patch.object(parse_agent, "_build_llm_client", return_value=(fake_client, "stub-model")), patch.object(
            parse_agent.time, "sleep"
        ):
            result = parse_agent.call_llm("system", "paper")

        self.assertIsNone(result)
        self.assertEqual(create.call_count, 1)

    def test_parse_cli_failure_is_nonzero(self):
        with patch.object(
            parse_agent, "extract_paper_info", return_value={"file": "paper.pdf", "error": "failed"}
        ), patch.object(sys, "argv", ["parse_agent.py", "--pdf", "paper.pdf"]):
            with self.assertRaises(SystemExit) as raised:
                parse_agent.main()

        self.assertEqual(raised.exception.code, 1)


class TestArchiveAgent(unittest.TestCase):
    def test_sanitize_filename_removes_path_separators(self):
        safe = archive_agent._sanitize_filename("../unsafe/name?.pdf")

        self.assertNotIn("/", safe)
        self.assertNotIn("?", safe)
        self.assertTrue(safe)

    def test_report_escapes_markdown_table_content(self):
        with tempfile.TemporaryDirectory() as output_dir:
            path = archive_agent.generate_report(
                {
                    "title": "Paper",
                    "authors": "Author | One",
                    "category": "cat",
                    "arxiv_url": "https://arxiv.org/abs/1",
                    "abstract": "Abstract",
                },
                {
                    "innovation": "Innovation",
                    "synthesis_conditions": "Condition",
                    "performance_metrics": [
                        {"metric": "metric | name", "value": 1, "unit": "unit"}
                    ],
                },
                output_dir=output_dir,
            )
            markdown = Path(path).read_text(encoding="utf-8")

        self.assertIn("Author \\| One", markdown)
        self.assertIn("metric \\| name", markdown)

    def test_report_skips_invalid_metric_items(self):
        with tempfile.TemporaryDirectory() as output_dir:
            path = archive_agent.generate_report(
                {"title": "Paper"},
                {"performance_metrics": ["invalid", {"metric": "valid"}]},
                output_dir=output_dir,
            )
            markdown = Path(path).read_text(encoding="utf-8")

        self.assertIn("valid", markdown)
        self.assertNotIn("| invalid |", markdown)

    def test_report_uses_distinct_path_for_same_title_different_ids(self):
        with tempfile.TemporaryDirectory() as output_dir:
            first = archive_agent.generate_report(
                {"title": "Same title", "arxiv_url": "https://arxiv.org/abs/1"},
                {},
                output_dir=output_dir,
            )
            second = archive_agent.generate_report(
                {"title": "Same title", "arxiv_url": "https://arxiv.org/abs/2"},
                {},
                output_dir=output_dir,
            )

            self.assertNotEqual(first, second)
            self.assertTrue(Path(first).exists())
            self.assertTrue(Path(second).exists())

    def test_reports_with_different_arxiv_ids_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as output_dir:
            first = archive_agent.generate_report(
                {"title": "Same title", "arxiv_url": "https://arxiv.org/abs/1"},
                {},
                output_dir=output_dir,
            )
            second = archive_agent.generate_report(
                {"title": "Same title", "arxiv_url": "https://arxiv.org/abs/2"},
                {},
                output_dir=output_dir,
            )

        self.assertNotEqual(first, second)

    def test_archive_cli_write_failure_is_nonzero(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "result.json"
            input_path.write_text(json.dumps({"title": "Paper"}), encoding="utf-8")
            with patch.object(archive_agent, "generate_report", return_value=None), patch.object(
                sys,
                "argv",
                ["archive_agent.py", "-i", str(input_path)],
            ):
                with self.assertRaises(SystemExit) as raised:
                    archive_agent.main()

        self.assertEqual(raised.exception.code, 1)

    def test_archive_cli_invalid_json_is_nonzero(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "invalid.json"
            input_path.write_text("{not-json", encoding="utf-8")
            with patch.object(
                sys, "argv", ["archive_agent.py", "-i", str(input_path)]
            ):
                with self.assertRaises(SystemExit) as raised:
                    archive_agent.main()

        self.assertEqual(raised.exception.code, 1)


class TestCliArguments(_CliTestMixin, unittest.TestCase):
    def test_all_cli_help_paths_exit_zero(self):
        for module in (main, search_agent, parse_agent, archive_agent):
            with self.subTest(module=module.__name__):
                self._assert_cli_exit(module, ["--help"], 0)

    def test_all_cli_missing_required_arguments_exit_two(self):
        for module in (main, search_agent, parse_agent, archive_agent):
            with self.subTest(module=module.__name__):
                self._assert_cli_exit(module, [], 2)

    def test_main_help_works_without_optional_dependencies(self):
        completed = subprocess.run(
            [sys.executable, "main.py", "--help"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 0)
        self.assertIn("--query", completed.stdout)


class TestProjectFiles(unittest.TestCase):
    def test_runtime_requirements_match_direct_imports(self):
        requirements = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")

        self.assertNotIn("requests==", requirements)
        self.assertIn("arxiv==", requirements)
        self.assertIn("pdfplumber==", requirements)
        self.assertIn("openai==", requirements)
        self.assertIn("python-dotenv==", requirements)

    def test_docker_and_ci_exclude_sensitive_runtime_artifacts(self):
        dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
        dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
        workflow = (PROJECT_ROOT / ".github" / "workflows" / "test.yml").read_text(
            encoding="utf-8"
        )

        self.assertIn("USER app", dockerfile)
        self.assertNotIn("build-essential", dockerfile)
        self.assertIn(".env*", dockerignore)
        self.assertIn("python -m unittest discover -s tests -v", workflow)


class TestMainPipeline(unittest.TestCase):
    def test_main_pipeline_failure_is_nonzero(self):
        with patch.object(main, "run_pipeline", return_value=None), patch.object(
            sys, "argv", ["main.py", "-q", "paper"]
        ):
            with self.assertRaises(SystemExit) as raised:
                main.main()

        self.assertEqual(raised.exception.code, 1)

    def test_main_rejects_invalid_cli_values(self):
        for argv in (
            ["main.py", "-q", "paper", "--max-chars", "0"],
            ["main.py", "-q", "   "],
            ["main.py", "-q", "paper", "--output-dir", ""],
        ):
            with self.subTest(argv=argv):
                with patch.object(sys, "argv", argv):
                    with self.assertRaises(SystemExit) as raised:
                        main.main()
                self.assertEqual(raised.exception.code, 2)

    def test_run_pipeline_creates_requested_directories(self):
        paper = SimpleNamespace(
            title="Paper",
            authors=[],
            primary_category="cs.AI",
            entry_id="https://arxiv.org/abs/1",
            summary="Abstract",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "reports"
            pdf_dir = Path(temp_dir) / "pdfs"
            report_path = str(output_dir / "Paper.md")
            with patch.object(main.search_agent, "search_papers", return_value=[paper]), patch.object(
                main.search_agent, "download_pdf", return_value=str(pdf_dir / "paper.pdf")
            ), patch.object(
                main.parse_agent, "extract_paper_info", return_value={"innovation": "clear"}
            ), patch.object(main.archive_agent, "generate_report", return_value=report_path):
                result = main.run_pipeline(
                    " paper ",
                    output_dir=str(output_dir),
                    pdf_dir=str(pdf_dir),
                )

            self.assertEqual(result, report_path)
            self.assertTrue(output_dir.is_dir())
            self.assertTrue(pdf_dir.is_dir())

    def test_run_pipeline_rejects_invalid_direct_arguments(self):
        with self.assertRaises(ValueError):
            main.run_pipeline("paper", max_chars=0)

    def test_main_does_not_swallow_unexpected_exception(self):
        with patch.object(main, "run_pipeline", side_effect=RuntimeError("unexpected")), patch.object(
            sys, "argv", ["main.py", "-q", "paper"]
        ):
            with self.assertRaises(RuntimeError):
                main.main()

