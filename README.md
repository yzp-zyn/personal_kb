# Personal KB · 个人知识库助手

一个按 [Datawhale llm-universe C6 案例1](https://datawhalechina.github.io/llm-universe/#/C6/%E6%A1%88%E4%BE%8B1%EF%BC%9A%E4%B8%AA%E4%BA%BA%E7%9F%A5%E8%AF%86%E5%BA%93%E5%8A%A9%E6%89%8B) 的 RAG 思路重新整理的 Python 项目：抓取 GitHub README → 清洗并生成摘要 → 切分并写入 Chroma → 检索问答 → 给出参考来源。

项目已内置两份示例 Markdown 文档，安装依赖并填好 Key 后即可跑通“建索引 → 提问 → Streamlit 对话”。

> 想从零理解每个模块、RAG 流程和 Python 语法，见 [代码讲解](docs/代码讲解.md)。

## 获取代码

```powershell
git clone https://github.com/yzp-zyn/personal_kb.git
cd personal_kb
```

## 功能

- 分页抓取 GitHub 组织仓库及 README，自动处理限流提示、404、重试和断点续跑。
- 用大模型生成约 200 字的中文 README 摘要，失败任务记录到状态文件，不生成“风控/不存在”等临时文件。
- 支持本地 `.md` / `.txt` / `.pdf` 文档进入知识库。
- 文档切分、Embedding、Chroma 向量索引，检索结果带仓库名、链接、来源文件和相似度。
- RAG 问答：严格依据检索片段回答，并在 prompt 中防提示词注入。
- 智谱（`zhipuai`）与任意 OpenAI 兼容接口（DeepSeek、Moonshot、OpenAI 等）可切换。
- CLI 与 Streamlit 界面；SQLite/Chroma 数据与日志均在本地。

## 快速开始

### 1. 创建虚拟环境并安装依赖

在项目根目录 `personal_kb` 下执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> 如果 PowerShell 不允许激活脚本，也可以直接用 `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`，后面把 `python` 换成该解释器路径即可。

### 2. 配置 `.env`

```powershell
Copy-Item .env.example .env
notepad .env
```

最小配置（复用你现有的智谱 Key 即可）：

```dotenv
LLM_PROVIDER=zhipu
LLM_MODEL=glm-4-flash
LLM_API_KEY=你的智谱Key
EMBEDDING_PROVIDER=zhipu
EMBEDDING_MODEL=embedding-3
```

也可以不填 `LLM_API_KEY`，直接设置 `ZHIPUAI_API_KEY=...`。GitHub 抓取建议同时设置 `GITHUB_TOKEN`。

### 3. 先跑通本地示例

```powershell
# 对 data/knowledge 下的文档做向量索引
python -m personal_kb index

# 直接问一个问题
python -m personal_kb ask "Prompt Engineering 是什么？"

# 不了解当前状态时
python -m personal_kb stats
```

启动网页界面：

```powershell
python run_streamlit.py
```

浏览器打开终端里给出的本地地址，例如 `http://localhost:8501`。在受限终端中直接运行 `streamlit run` 可能会在写入 `C:\Users\<用户名>\.streamlit` 时报 `WinError 5`；`run_streamlit.py` 会把 Streamlit 的用户配置放到项目内的 `.streamlit_home`，并关闭首次运行邮箱提示。未激活虚拟环境时，也可以用完整路径启动：

```powershell
.\.venv\Scripts\python.exe run_streamlit.py
```

## 从 GitHub 构建知识库

```powershell
# 只抓 5 个仓库试水，避免一次消耗过多额度和时间
python -m personal_kb fetch --org datawhalechina --limit 5

# 为这 5 个仓库生成摘要（与 fetch 的 --limit 保持一致）
python -m personal_kb summarize --delay 1

# 重建向量索引（会把所有 knowledge 文档都索引进去）
python -m personal_kb index

# 或一键执行：fetch → summarize → index
python -m personal_kb build --org datawhalechina --limit 5 --delay 1
```

常用过滤与续跑参数：

- `--repos pumpkin-book,prompt-engineering-for-developers`：只处理指定仓库。
- `--force`：忽略已有 README / 摘要，重新抓取或生成。
- `--delay 1`：每次大模型调用后等待 1 秒；免费/低额度账号可适当调大。
- `summarize` 默认跳过已生成的摘要，因此中断后直接重跑即可续跑。

README 和摘要的落盘位置：

```text
data/raw/<org>/<repo>/README.md
data/knowledge/readme_summary/<org>/<repo>.md
```

> 未配置 `GITHUB_TOKEN` 时，GitHub 匿名限额约为 60 次/小时。完整抓取一个组织通常需要更多额度；请在 `.env` 中设置 Token。仓库清单会先保存，抓取中断后再运行会跳过已下载的 README。

## 加入自己的资料

把 `.md`、`.txt`、`.pdf` 文件放进 `data/knowledge/`（可以建子目录），然后重新执行：

```powershell
python -m personal_kb index
```

PDF 优先用 PyMuPDF 提取文本，失败时回退到 pypdf；扫描版 PDF 没有文字层，暂不支持 OCR。想复现教程里的“南瓜书”问答，可下载 [pumpkin_book.pdf](https://github.com/datawhalechina/pumpkin-book/releases) 放入 `data/knowledge/` 后重建索引。

## 项目结构

```text
personal_kb/
├─ app/
│  └─ streamlit_app.py          # 网页聊天界面
├─ data/
│  ├─ knowledge/                # 手工文档 + 自动摘要（索引来源）
│  ├─ raw/                      # GitHub README 原始文件
│  ├─ vector/chroma/            # Chroma 持久化索引
│  ├─ meta/                     # 仓库清单、抓取/摘要/索引状态
│  └─ logs/                     # 运行日志
├─ personal_kb/
│  ├─ cli.py                    # pkb 命令行
│  ├─ config.py                 # .env 与 Settings
│  ├─ github_source.py          # GitHub 抓取
│  ├─ text_processing.py        # Markdown 清洗
│  ├─ summarize.py              # LLM 摘要
│  ├─ documents.py              # 文档加载、切分、仓库元数据补全
│  ├─ providers.py              # 智谱 / OpenAI 兼容接口
│  ├─ vector_store.py           # Chroma 建库与检索
│  ├─ rag.py                    # 检索增强问答
│  ├─ logging_utils.py
│  ├─ utils.py
│  └─ errors.py
├─ tests/                       # unittest 测试
├─ docs/                        # 额外说明文档（代码讲解）
├─ .streamlit/config.toml       # 关闭首次邮箱提示与统计上报
├─ run_streamlit.py             # 启动界面（使用项目内 Streamlit 配置目录）
├─ .env.example
├─ requirements.txt
└─ pyproject.toml
```

## 架构

```text
GitHub API ──> 清洗/摘要(LLM) ─┐
本地 PDF/MD/TXT ───────────────┴──> data/knowledge
                                          │
                                          ▼
                              切分 → Embedding → Chroma
                                          │
              问题 → Embedding → Top-k 片段 → Prompt + LLM → 回答 + 参考来源
```

对应 RAG 的三个阶段：

1. **索引（Indexing）**：读取 README/本地文档，清洗、摘要、切分、向量化并存入 Chroma。
2. **检索（Retrieval）**：把问题向量化，从 Chroma 取余弦相似度最高的 top-k 片段。
3. **生成（Generation）**：把片段编号后放进 prompt，让模型只依据片段回答，并展示来源。

## 配置项

完整列表见 [.env.example](.env.example)。关键项：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `GITHUB_TOKEN` | 空 | GitHub Token，建议配置；也兼容 `TOKEN` |
| `GITHUB_ORG` | `datawhalechina` | 默认组织 |
| `PKB_DATA_DIR` | `data` | 数据根目录，相对路径以项目根为基准 |
| `LLM_PROVIDER` | `zhipu` | `zhipu` 或 `openai_compatible` |
| `LLM_MODEL` | `glm-4-flash` | 对话模型 |
| `LLM_API_KEY` | 空 | 对话 API Key；智谱也可用 `ZHIPUAI_API_KEY` |
| `LLM_BASE_URL` | 空 | `openai_compatible` 必填，例如 `https://api.deepseek.com` |
| `EMBEDDING_PROVIDER` | 跟随 LLM | `zhipu` 或 `openai_compatible` |
| `EMBEDDING_MODEL` | `embedding-3`（智谱） | 向量模型；不同模型的向量维度可能不同 |
| `EMBEDDING_API_KEY` | 按 provider 回退 | 不填时复用同 provider 的 Key 或厂商环境变量 |
| `EMBEDDING_BASE_URL` | 复用 LLM 的 base URL | `openai_compatible` 需要 |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `100` | 切分字符数 / 重叠字符数 |
| `RETRIEVAL_K` | `4` | 默认召回片段数 |
| `SUMMARY_DELAY_SECONDS` | `1.0` | 摘要调用间隔 |
| `COLLECTION_NAME` | `personal_kb` | Chroma collection 名 |

切换到 DeepSeek 等 OpenAI 兼容服务时，示例：

```dotenv
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
LLM_API_KEY=sk-xxx

# 若该服务没有 embedding 接口，单独配置向量模型：
EMBEDDING_PROVIDER=zhipu
EMBEDDING_MODEL=embedding-3
ZHIPUAI_API_KEY=你的智谱Key
```

> 更换 embedding provider / model 后必须重新运行 `python -m personal_kb index`。程序会记录索引使用的模型和维度，并在不一致时提示重建，避免“用不同向量模型检索旧索引”的静默错误。

## 与 C6 教程的对应与改动

| 教程中的文件/概念 | 本项目中的位置 |
| --- | --- |
| `test_get_all_repo.py` | `personal_kb/github_source.py` |
| `text_summary_readme.py` | `personal_kb/summarize.py` + `text_processing.py` |
| `create_db.py` / `call_embedding.py` | `personal_kb/documents.py` + `vector_store.py` + `providers.py` |
| `QA_chain_self.py` / 检索问答链 | `personal_kb/rag.py` |
| `run_gradio.py` | `app/streamlit_app.py` |
| RAG 索引 / 检索 / 生成 | 相同的三段式流程 |

保留的核心做法：

- Datawhale 组织 README 作为知识源，先用 LLM 压缩为摘要再进入知识库。
- 文本切分、Embedding、Chroma 向量库、top-k 检索、上下文拼接、带约束的生成。
- 多模型服务的统一入口。

相对教程原代码做的工程化改进：

- **修复分页**：GitHub 的 `page` 从 1 开始、`per_page` 最大 100；原代码 `page=0, per_page=200` 会漏掉仓库。现在正确分页并排序。
- **可靠抓取**：增加超时、有限重试、限流提示、断点续跑、单仓库失败不中断整个任务。
- **不再用文件名表达状态**：失败/缺失不再生成“`_summary风控.md`”“`_summary不存在.md`”，而是统一写入 `summary_status.json`，索引时也不会把失败提示当知识。
- **清洗更克制**：原代码会删除“关注、链接、引用、版权、致谢、LICENSE”等词，容易误伤正文；现在只删明确的推广/打卡话术，并可通过配置关闭。
- **路径与配置集中化**：不再硬编码 `../database/...`，数据目录、模型、切分参数都走 `.env`。
- **来源可追溯**：索引片段携带仓库名、GitHub 链接、来源文件；回答会展示参考来源。
- **测试**：用 `unittest` 覆盖抓取分页、摘要状态、文档切分、向量检索和问答 prompt。

实现上，本项目把教程中较重的 LangChain 链式写法换成了更透明的直接调用：`requests` 抓 GitHub、`chromadb` 原生 API 建库、`zhipuai` / `openai` SDK 调模型；只保留了 `langchain-text-splitters` 做文本切分。这样更容易读懂每一步，也避免依赖已停止维护的 LangChain 旧版链式接口。服务层用 Streamlit 替代了教程中的 Gradio 示例。

## 测试

```powershell
python -m unittest discover -s tests -v
```

测试用假客户端和假向量验证流程，不会请求真实 API；向量测试会在临时目录中启动一个本地 Chroma。

## 注意事项

- `.env` 已被 `.gitignore` 忽略，不要提交 Key，也不要分享包含 Key 的截图或聊天记录。
- 摘要与 RAG 回答都由模型生成，可能存在误差；重要信息请展开“参考来源”核对原文。
- 索引、摘要和向量化都会调用模型接口并产生调用次数/费用。首次试验建议用 `--limit` 和 `--delay` 控制规模与速度。
- 知识库只回答库内内容；检索不到时系统会明确拒绝回答，而不是强行编造。
- 单个大 PDF 可能被切成很多片段，建库时请留意 API 额度。
- README 摘要由 `glm-4-flash` 等模型生成；你也可以修改 `personal_kb/summarize.py` 与 `personal_kb/rag.py` 中的 prompt 来适配自己的资料。
- `data/knowledge/` 中初始的两份示例 Markdown 来自 Datawhale 教程示例资料，仅用于演示；如需公开再分发，请遵循原仓库许可。

## 来源

- 教程：[个人知识库助手项目 · llm-universe C6](https://datawhalechina.github.io/llm-universe/#/C6/%E6%A1%88%E4%BE%8B1%EF%BC%9A%E4%B8%AA%E4%BA%BA%E7%9F%A5%E8%AF%86%E5%BA%93%E5%8A%A9%E6%89%8B)
- 参考实现：[Chat_with_Datawhale_langchain](https://github.com/logan-zou/Chat_with_Datawhale_langchain)
