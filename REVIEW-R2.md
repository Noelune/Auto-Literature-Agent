# REVIEW-R2：Auto-Literature-Agent

审查日期：2026-12-27
审查范围：完整通读运行代码、测试、依赖、Docker/CI 与 README；未修改业务代码，未读取认证示例文档。

## 问题清单（按严重度）

### P1

1. **CI 合约测试使用已不存在的 workflow 路径，导致测试必失败（Bug/文档漂移）**
   - `tests/test_smoke.py:416-426` 读取 `.github/workflows/test.yml`，仓库实际文件是 `.github/workflows/ci.yml`。
   - 同一测试还断言旧的测试命令，而现行 CI 在 `.github/workflows/ci.yml:25-26` 使用另一命令。
   - 真实结果：`python3 -m unittest discover -s tests -v` 执行 34 个测试，1 个 `ERROR`，进程退出码 1。

### P2

2. **README 快速开始与仓库内容不一致（文档漂移）**
   - `README.md:152-153` 和 `README.md:248-262` 引用了仓库不存在的配置模板与旧 workflow 路径。
   - 新克隆用户按文档执行配置步骤会在复制模板处失败；项目结构说明也会误导排查 CI。

3. **缺少运行时依赖时，LLM 客户端错误路径未生效（Bug/死代码）**
   - `parse_agent.py:330-339` 定义了惰性加载 helper，但 `parse_agent.py:191-195` 直接调用全局客户端对象。
   - 当依赖未安装而实际进入解析路径时，不会得到预期的可读依赖错误，而会在构造客户端处失败。

4. **测试没有覆盖真实外部链路（缺测试）**
   - 现有测试主要通过 stub/mock 覆盖参数、文本解析、报告生成和管线拼装；没有真实 PDF fixture、ArXiv 下载链路、缺依赖路径或完整 CLI 端到端测试。
   - 当前套件还被第 1 项阻断，CI 不能作为可靠回归门禁。

5. **依赖版本虽固定，但未提供可复现锁定文件或版本矩阵（依赖治理缺口）**
   - `requirements.txt` 使用精确版本，但没有哈希锁定、Python 版本兼容矩阵或定期依赖审计。
   - 本轮未把任何包判定为“已过时”：当前环境未进行成功的联网版本查询，不作无依据的最新版本结论。

## 验证结果

- `python3 -m unittest discover -s tests -v`：34 个执行，1 个错误，退出码 1。
- `python3 -m pytest -q`：环境未安装 `pytest`，未进入测试执行。
- 四个 CLI 的 `--help`：均退出码 0。
- 仅新增本审查文件；未修改业务代码、测试代码或配置文件。

## 结论

优先修复测试与 CI/README 的文件名和命令契约；其次修复缺依赖时的客户端加载路径，并补一条真实 PDF/CLI 回归测试。死代码主要集中在未被调用的惰性加载 helper。
