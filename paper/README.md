# paper/ 索引（LAHE 强相关文献，2026-11-05 建立）

- 共 35 篇，按与 LAHE 组件的关系分 7 类子目录。`_txt/` 是 pdftotext 抽取的全文，供检索与精读。
- 精读笔记：`/home/work/rsi/document/reading_notes/g1–g7*.md`；综述：`/home/work/rsi/document/reference_paper.md`。
- 筛选标准：spec 中点名的核心工作，加上与 LAHE 某个具体机制（学习效用打分、训练期干预/提示、撤除支架后的迁移、学生状态纠错）直接重合的 2025–2026 工作。泛泛的 harness 自进化工作不收录（`/home/work/research/paper/` 有 639 篇的大集合可查）。

| 类别 | arXiv / 来源 | 简称 | 标题 | 日期 |
|---|---|---|---|---|
| A 协同进化 | 2609.09134 | Yu et al. | Co-Evolving Harnesses and Models: On-Policy Correction Helps Weaker Models Catch Up Where Imitation Fails | 2026-09 |
| A | 2610.28069 | HarnessAdapt-RL | Training the Whole Agent, Not Just the Model | 2026-10 |
| A | 2610.26426 | HarnessRL | Co-Evolving Policies with a Just-in-Time Training Harness for Open-Ended RL | 2026-10 |
| A | 2610.10426 | CoTrace | Data Recipes for Training Terminal Agents with Harness-Model Co-Evolution | 2026-10 |
| A | 2607.22688 | Co-Harness | Co-Evolving Harnesses and Model Weights for LLM Agents | 2026-07 |
| A | 2609.00196 | WHALE | A Simple Recipe for Joint Harness-Weight Optimization | 2026-08 |
| A | 2609.24974 | Harness-Zero | Harness Distillation via Agent-as-Harness | 2026-09 |
| B 训练期脚手架/内化 | 2610.01235 | HAT | Harness Annealing: Learning to Act with Less External Control | 2026-10 |
| B | 2609.13739 | HarnessBandit | Joint Learnability–Transferability Scheduling for Multi-Harness Agentic RL | 2026-09 |
| B | 2607.21419 | PATS | Policy-Aware Training Scaffolding for Agentic RL | 2026-07 |
| B | 2610.18807 | SkillScaffold | Scaffolding Agentic RL with Policy-Adaptive Skill Credit Assignment and Selective Injection | 2026-10 |
| B | 2609.22247 | CHART | A Harness-Rotation Curriculum for Harness-Robust Search Agents | 2026-09 |
| B | 2609.04518 | Multi-Harness RL | Multi-Harness RL for Coding Agents: Training Gains and Harness Dependence | 2026-09 |
| C 提示/特权信息 | 2604.00698 | HiLL | Learning to Hint for Reinforcement Learning | 2026-04 |
| C | 2609.29051 | PSP | From Self-Distillation to Self-Practice: Privileged Information for Multi-Turn Agents | 2026-09 |
| C | 2602.04942 | π-Distill | Privileged Information Distillation for Language Models | 2026-02 |
| C | 2601.18734 | OPSD | Self-Distilled Reasoner: On-Policy Self-Distillation for LLMs | 2026-01 |
| C | 2510.19807 | Scaf-GRPO | Scaffolded Group Relative Policy Optimization | 2025-10 |
| C | 2602.03143 | SAGE | Self-Hinting Language Models Enhance Reinforcement Learning | 2026-02 |
| D 学生状态纠错 | 1011.0686 | DAgger | A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning | 2010/2011 |
| D | 2410.05434 | LEAP | Better than Your Teacher: LLM Agents that Learn from Privileged AI Feedback | 2024-10 |
| D | 2512.14895 | OEC | Imitation Learning for Multi-turn LM Agents via On-policy Expert Corrections | 2025-12 |
| D | 2607.04574 | Few Teacher Steps | A Few Teacher Steps Go a Long Way: Cost-Efficient On-Policy Data Augmentation | 2026-07 |
| D | 2609.34036 | UOPD | Uncertainty-Aware Intervention for On-Policy Distillation of Multi-Turn Agents | 2026-09 |
| E 学习效用/影响 | ICML 2025 (PMLR v267) | NICE | Data Selection for Instruction Tuning in LLMs with Non-differentiable Evaluation Metric | 2025 |
| E | 2402.04333 | LESS | Selecting Influential Data for Targeted Instruction Tuning | 2024-02 |
| E | 2602.21492 | GradAlign | Gradient-Aligned Data Selection for LLM Reinforcement Learning | 2026-02 |
| E | 2510.26491 | CROPI | Data-Efficient RLVR via Off-Policy Influence Guidance | 2025-10 |
| E | 2410.14208 | Montessori-Instruct | Generate Influential Training Data Tailored for Student Learning | 2024-10 |
| E | 2502.00955 | DITS | Efficient Multi-Agent System Training with Data Influence-Oriented Tree Search | 2025-02 |
| F 教学/课程理论 | 1805.03643 | L2T | Learning to Teach | 2018-05 |
| F | 2012.02096 | PAIRED | Emergent Complexity and Zero-shot Transfer via Unsupervised Environment Design | 2020-12 |
| F | 1910.07224 | ALP-GMM | Teacher Algorithms for Curriculum Learning of Deep RL in Continuously Parameterized Environments | 2019-10 |
| G 环境/搜索器 | 2407.18901 | AppWorld | A Controllable World of Apps and People for Benchmarking Interactive Coding Agents | 2024-07 |
| G | 2507.19457 | GEPA | Reflective Prompt Evolution Can Outperform Reinforcement Learning | 2025-07 |
| A（v0.3 补充） | 2610.22791 | Self-HPO | Self-Evolving Coding Agents via Harness–Policy Optimization | 2026-10 |
| A（v0.3 补充） | 2610.36469 | CoHARL | Co-Evolving Agent Policies and Executable Harnesses | 2026-10 |
| A（v0.3 补充） | 2610.25078 | CoEvo-RSI | When Harnesses Evolve, Which Models Should Follow?（brain–body mismatch） | 2026-10 |
| H 内化/外化分工 | 2608.01234 | COVE | Learning What to Remember and What to Internalize in LLM Self-Evolution | 2026-08 |
| H | 2607.28802 | Model or Harness? | An Interaction-Centric Taxonomy for Localizing Agent Failures | 2026-07 |
| H | 2609.11677 | Ecdysis | Efficient and Effective Training of Runtime Harnesses for LLM Agents | 2026-09 |
| D（v0.3.1 补充） | 2605.25338 | CausalFlow | Causal Attribution and Counterfactual Repair for LLM Agent Failures | 2026-05 |
| D（v0.3.1 补充） | 2608.24114 | AHEAD | Adaptive Hindsight with Environment-Augmented Distillation for Agentic RL | 2026-08 |
| D（v0.3.1 补充） | 2610.10478 | Before They Can Solve | Predicting Post-Training Coding-Agent Performance from Base Models | 2026-10 |
| H（v0.3.1 补充） | 2610.02858 | HAD | Harness-Aware Distillation for Small Language Model Agents | 2026-10 |
| H（v0.3.1 补充） | 2610.27157 | Scaffold Separations | Understanding the Benefits of Scaffolds through Computational Separations | 2026-10 |

v0.3 / v0.3.1 补充的 11 篇已精读，笔记见 `document/reading_notes/g8_internalize_coevolution.md` 与 `g9_repair_and_distillation.md`。
