# DiffSinger Ultra-Dry Voicebank Playbook, Wiki & 4D Physical QC Toolkit

> 从踩坑 125 轮几乎零进展，到在单卡消费级 GPU（RTX 4060 8 GB）上沉淀出 **1.6 小时超干纯净声库（训练集 `96.01 min` / 510 段 + 永久冻结纯现场验证集 `8.39 min` / 44 段）** 与 **$0 外部 API 成本** 的全本地物理质检闭环。
>
> 本仓库分享**完整工程方法论、避坑 Wiki、AI Agent 协作宪法（`AGENTS.md`）、人类真耳校准后的 4D 立体声物理硬门禁 v2 与可复用的歌手无关 Python 工具链**。无论你是自己动手、还是用 AI Coding Agent 训练任意歌手/语种的 DiffSinger 声库，都可以直接 `git clone` 复用并绕开我们踩过的所有深坑。

> **免责与脱敏声明**：本仓库**不包含**任何 API 密钥（`.env`）、个人路径、原始录音、分离后干声 WAV 或模型权重文件，仅公开聚合统计指标、匿名化校准基准与通用工程代码。所有声库实验均仅限个人学习与科研用途，非商业、非公开。

---

## 一、最终 1.6 小时封版成果摘要（Batch 12 Clean Verified）

完整数据快照见 [`wiki/state.md`](wiki/state.md) 与 [`results/batch_12_clean_milestone_summary.json`](results/batch_12_clean_milestone_summary.json)：

| 核心指标 | 正式训练集 (`train`) | 永久冻结验证集 (`validation`) | 说明 |
|---|---:|---:|---|
| **有效片段数** | **510 段**（500 纯现场 + 10 人类真耳放行极干独唱） | **44 段**（100% 纯现场） | 合计 **554 段**（`0` 重复 PCM16、`0` 重叠） |
| **有效净时长** | **`5,760.528 s`（`96.01 min` / `1.60 h`）** | **`503.440 s`（`8.39 min`）** | 全库 **`104.40 min`（`1.74 h`）** |
| **音频与分离规格** | 44.1 kHz / 单声道 / PCM16 WAV | 44.1 kHz / 单声道 / PCM16 WAV | **100% 单步 BS-RoFormer**；`0` 老 HTDemucs；`0` 破坏性去混响/去和声改写 |
| **原始电平一致性** | 中位 **`-25.89 dBFS`**（`level_normalized = false`） | 中位 **`-26.01 dBFS`** | 训/验中位差仅 **`+0.12 dB`**（声学域高度一致，未做失真归一化） |
| **有效音域（Praat 支撑）** | **`G3–A5`**（`<C4: 402.10 s` / `>F5: 19.67 s`） | `G#3–E5`（`<C4: 20.14 s`） | 覆盖主唱自然音域与高低音尾区 |
| **音素覆盖（39 项日语）** | **32 / 39**（缺省 7 项如实记 0，绝不造假） | 27 / 39 | 经官方 `check --complete --audio` `0 errors`、`quality_tail` `0 skips` |
| **商业/同人 CD 残留** | **0 段**（100 段经四维物理+真耳复听留用 `0/100`） | **0 段** | 跨集 7 项交集全空 + 冻结验证曲名零命中 |
| **新版闭环外部 API 费用** | **`$0.00`**（Batch 11–12 全本地物理门禁 + 真耳终审） | **`$0.00`** | 彻底摆脱对付费多模态云端听审的依赖 |

---

## 二、标准全本地 `$0` 生产闭环架构

```mermaid
flowchart LR
    S["原始音频源<br/>优先近麦直播/清唱/弹唱"] --> BS["单步 BS-RoFormer<br/>toolkit/separate_bs_roformer.py"]
    BS -->|"保留真实 2ch 立体声"| ST["stereo_vocals/"]
    BS -->|"无损未归一化单声道"| MO["mono_vocals/"]
    MO --> MDS["官方 MakeDiffSinger GPU<br/>run_pipeline → check → quality_tail → export"]
    ST --> G4["4D 立体声物理硬门禁 v2<br/>toolkit/physical_gates_4d.py<br/>(只读计分，绝不改写 WAV)"]
    MDS --> G4
    G4 --> SC["按物理风险降序抽检<br/>toolkit/spot_check_report.py<br/>(最险边界排 #1，绝不挑软柿子)"]
    SC --> AU["最终防泄漏与画像审计<br/>toolkit/corpus_audit.py"]
    AU --> DS["DiffSinger 正式训练"]
```

---

## 三、训声库必看：最值钱的 6 个避坑结论（完整 12 坑见 [`wiki/pitfalls.md`](wiki/pitfalls.md)）

| # | 血泪深坑 | 本项目实测教训 | 正确做法 |
|---:|---|---|---|
| **1** | **用老 HTDemucs 或链式去混响/去和声“洗音”** | 老 Demucs 转化率仅 ~1%；链式 Karaoke/De-Reverb 改写会严重腐蚀高频泛音与自然气口 | **只用单步 `model_bs_roformer_ep_317_sdr_12.9755.ckpt`**；De-Reverb 与 Karaoke 仅作**只读物理仪表**，超标直接淘汰 |
| **2** | **把单声道复制 `[x, x]` 喂给立体声去混响模型** | `dereverb_mel_band_roformer` 依赖左右声道去相关信号；喂伪立体声 `[x, x]` 会让混响读数**静默归零** | 必须保留真实 2 声道 BS-RoFormer 切片输入（`toolkit/physical_gates_4d.py` 会自动检测并报警） |
| **3** | **迷信商业 CD 和多模态 AI 直听放行** | Batch 12 经两级 AI 直听放行的 190 段棚录/翻唱中，**180/190 不合格（商业 CD 留用 `0/100`）**；AI 对板式混响、宽声像低电平叠声、重 EQ 和 15ms 硬切存在盲区 | 优先采**近麦直播/清唱/弹唱**；任何外部素材先过**人类校准 4D 立体声物理硬门禁 v2**（22 条真耳标尺盲测拦截率 **100%**） |
| **4** | **私自发明 10ms 刑侦规则凌驾于官方 MakeDiffSinger** | 把日语自然母音无声化（`し/す/き/く`）、滑音颤音和 10ms 尾界分歧一票否决，导致连续 **85 轮净增 0 秒** | 官方 `check.py --complete --audio` + `quality_tail.py` 为唯一标注权威，把严格度花在声学纯净度上 |
| **5** | **人工抽检只挑“中位数/代表样本”** | 代表样本会掩盖最接近红线的湿混响和硬切漏网之鱼 | 强制按**物理风险分降序**生成抽检页（`toolkit/spot_check_report.py`），从 **#1 最险样本**开始听，一听就能划清精确门禁切线 |
| **6** | **靠追加流水账和无熔断定时循环驱动 AI Agent** | 堆积出 1,010 行过时状态文档、125 个轮次目录、540+ 一次性脚本，引发上下文腐烂与“幻觉回音室” | 用极短 **`AGENTS.md`** + 覆写维护的 **`wiki/`**（SSOT）+ **连续 2–3 轮 0 产出强制停机熔断** |

---

## 四、给想复用到自己声库的人：快速开始

### 1. 克隆并安装工具链依赖

```bash
git clone <your-repo-url>
cd <repo-dir>

python -m venv .venv_toolkit
# 激活环境并先安装匹配你显卡驱动的 PyTorch CUDA，再安装工具依赖：
pip install -r toolkit/requirements-toolkit.txt
```

*(本仓库不需要 `.env` 即可全本地运行；如果你自行扩展云端听审，可参考 `.env.example`。)*

### 2. 下载 3 个只读/分离模型权重（放本地 `sep_models/`，勿提交 Git）

- `model_bs_roformer_ep_317_sdr_12.9755.ckpt`（主唱单步分离）
- `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt`（门禁 A 只读立体声去混响仪）
- `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt`（门禁 B 只读立体声和声仪）

### 3. 按 SOP 跑通你的声库

完整逐命令手册请直接阅读 **[`wiki/playbooks/new-voicebank-sop.md`](wiki/playbooks/new-voicebank-sop.md)** 与 **[`toolkit/README.md`](toolkit/README.md)**：

1. **单步分离（保留真实立体声 + 无损单声道）**：`python toolkit/separate_bs_roformer.py ...`
2. **切句 + 官方 MakeDiffSinger GPU 流水线**：`run_pipeline.py` → `check.py --complete --audio` → `quality_tail.py` → `export_diffsinger.py`
3. **4D 立体声物理硬门禁 v2（只读）**：`python toolkit/physical_gates_4d.py ... --thresholds results/physical_gates_v2_thresholds.json`
4. **反挑软柿子风险降序抽检页**：`python toolkit/spot_check_report.py ... --only-passed`
5. **训前终审（重复 PCM / 7 维防泄漏 / RMS / 音域 / 音素）**：`python toolkit/corpus_audit.py ...`

> **如果你用 AI Coding Agent（Gemini / Codex / Claude / Antigravity）帮你干活**：把仓库里的 [`AGENTS.md`](AGENTS.md) 和 [`wiki/`](wiki/index.md) 保留在你的项目根目录，开新需求时让 Agent 先读 `wiki/index.md`，即可直接继承全套避坑铁律与防空转熔断机制。

---

## 五、仓库目录一览

```text
.
├── README.md                                  # 项目总览与快速上手
├── AGENTS.md                                  # AI Agent 工程宪法（权威优先级 + 熔断护栏 + Wiki 路由）
├── .gitignore                                 # 默认拒绝策略：严防密钥、原音、模型权重与临时产物误提交
├── .env.example                               # 可选环境变量模板（v2 全本地闭环无需任何付费 Key）
├── wiki/                                      # 单一真相源（SSOT）工程知识库
│   ├── index.md                               # Wiki 总目录与按需调取路由
│   ├── state.md                               # 1.6 小时封版声库完整指标快照
│   ├── decisions.md                           # 架构与策略决策账本（ADR-01 ~ ADR-09）
│   ├── standards.md                           # 4D 立体声物理硬门禁 v2 阈值与官方质检规范
│   ├── pitfalls.md                            # 音频 / 标注 / AI Agent 12 大实测避坑指南
│   └── playbooks/
│       └── new-voicebank-sop.md               # 零基础复现任意歌手 DiffSinger 声库 SOP
├── toolkit/                                   # 可直接运行的歌手无关 Python CLI 工具链
│   ├── README.md                              # 工具链命令手册
│   ├── requirements-toolkit.txt               # 纯净依赖清单（无本地绝对路径）
│   ├── separate_bs_roformer.py                # 单步 BS-RoFormer 分离（同步保留真实立体声与单声道）
│   ├── physical_gates_4d.py                   # 只读 4D 立体声物理硬门禁（支持 CUDA 全量 & CPU 预筛）
│   ├── spot_check_report.py                   # 按物理风险降序生成的交互式 HTML & M3U8 抽检页
│   └── corpus_audit.py                        # 终审审计器（PCM16 去重 / 7 维防泄漏 / RMS / 音域音素）
└── results/                                   # 脱敏后的实测基准数据与即用配置
    ├── batch_12_clean_milestone_summary.json  # 1.6 小时封版脱敏统计 JSON
    ├── batch_12_physical_calibration_22.json  # 22 条真耳标尺四维物理校准 & ROC-AUC 基准
    └── physical_gates_v2_thresholds.json      # 4D 物理硬门禁 v2 即用阈值配置
```
