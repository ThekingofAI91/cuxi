# 04 · scenes/ 场景层（persona_chat）

> 目录：[scenes/persona_chat/](../../scenes/persona_chat/)。场景层定义"和谁对话"：角色数据模型、技能包加载、场景注册表、提示词装配、角色卡 IO、自建角色与剧情存档。
> `scenes/__init__.py` 为空壳；当前唯一场景是 `persona_chat`，对外导出 `PersonaChatSceneConfig`。

## 数据模型：models.py — CharacterDef

[models.py](../../scenes/persona_chat/models.py) 定义角色数据类 **`CharacterDef`**（L10，dataclass），是角色卡、提示词装配、场景配置共用的核心结构。主要字段：

| 字段 | 说明 |
|------|------|
| `id` / `name` / `display_name` | 角色 ID 与名称 |
| `role_prompt` | 角色主提示词（人设核心） |
| `first_mes` | 开场白 |
| `mes_example` | 示例对话 |
| `scenario` / `personality` | 场景与性格补充 |
| `lorebook` | 世界书条目（关键词触发的设定注入） |
| `zone` | 内部检索策略标记：`education`（重专业、可溯源）/ `entertainment`（轻检索、重口吻）。选人页不再按此分区，五位角色平铺在同一列表 |
| `theme` | 配色档位（jung=original / adler=noir / wangyangming=paper / fengge=street / zhangxuefeng=live），只切局部配色；人物主视觉是房间画面 `frontend/assets/rooms/<id>.webp` |
| `chroma_collection` | 该角色的 ChromaDB collection 名 |
| 其余 | 采样参数、功能开关（`enable_verification` 等，见 `routes.py` 的 `_sampling_for`） |

> 人设、性格、场景、世界书、示例对话、开场白、口吻要求与后历史指令的**唯一来源**是 `data/persona_chat/skills/<id>.md`（由 [skill_loader.py](../../scenes/persona_chat/skill_loader.py) 读取，按 mtime 失效缓存）。`characters/*.py` 只保留身份展示、资源路径与采样参数。

## 人设技能包：skill_loader.py

[skill_loader.py](../../scenes/persona_chat/skill_loader.py)——把角色设定从 Python 常量搬到 Markdown 技能包，代码只负责装配。

```
data/persona_chat/skills/
  jung.md / adler.md / wangyangming.md / fengge.md / zhangxuefeng.md
  _defaults-education.md / _defaults-entertainment.md   # 自建角色创建时的口吻与后历史指令模板
  legend-narrator.md                                    # 传奇叙述者契约
```

- 分工：技能包正文管**人设与文面契约**（口吻、禁忌、知识边界、输出格式、示例对话）；向量库管**事实依据**（可标 `[n]` 回溯到原书章节）。
- 角色设定唯一来源是技能包；人设、世界书、示例、开场白、口吻、后历史指令都从同一文件读。分节留空即清空该项，不再从 Python 回填。技能缺失或人设为空时明确报错。
- 缓存按文件 mtime 失效：改 Markdown 不用重启进程，同一请求内多次读取只落一次磁盘 IO。

| 函数 | 行号 | 说明 |
|------|------|------|
| `_split_frontmatter(text)` | L61 | 解析 `---` 包裹的 frontmatter（id / name 等元数据） |
| `load_skill(name)` / `list_skills()` | L146 / L174 | 读取技能包原文 / 列出可用技能 |
| `resolve_role_prompt(character)` | L186 | 取角色主提示词（人设正文） |
| `parse_persona_sections(text)` | L282 | 把正文按小节拆成结构化 `PersonaSections` |
| `resolve_persona_sections(character)` | L325 | 读取并解析某角色的全部小节（带 mtime 缓存） |
| `persona_from_fields(...)` / `default_persona_sections(...)` | L342 / L353 | 自建角色从字段合成小节 / 默认模板小节 |
| `render_persona_skill(...)` | L367 | 把小节渲染回 Markdown（导出 / 保存自建角色技能包） |
| `normalize_lorebook(...)` | L391 | 世界书词条规范化（兼容旧的「核心概念词条」标题） |
| `legend_prompt_template()` | L417 | 读取传奇叙述者契约模板 |
| `invalidate_cache()` | L426 | 清空缓存（测试/热更新用） |

## 场景注册：config.py

[config.py](../../scenes/persona_chat/config.py)：

- **`PersonaChatSceneConfig`**（L19）：场景注册中心。持有场景 id / 展示名 / 描述 / **`characters` 字典**（5 位内置角色）
- 启动时（L115 起）从 `custom_store` 加载用户自建角色合并进 `characters`，处理与内置角色 id 冲突
- 单例导出 `persona_chat_config`，由 `main.py` 经 `framework/runtime.set_scene_config()` 注入运行时

### characters/ — 内置角色定义

每人物一个文件，返回 `CharacterDef`：

| 文件 | 人物 | zone | theme | 房间画面 |
|------|------|------|------|------|
| [jung.py](../../scenes/persona_chat/characters/jung.py) | 荣格 | education | original | `frontend/assets/rooms/jung.webp` |
| [adler.py](../../scenes/persona_chat/characters/adler.py) | 阿德勒 | education | noir | `frontend/assets/rooms/adler.webp` |
| [wangyangming.py](../../scenes/persona_chat/characters/wangyangming.py) | 王阳明 | education | paper | `frontend/assets/rooms/wangyangming.webp` |
| [fengge.py](../../scenes/persona_chat/characters/fengge.py) | 峰哥 | entertainment | street | `frontend/assets/rooms/fengge.webp` |
| [zhangxuefeng.py](../../scenes/persona_chat/characters/zhangxuefeng.py) | 张雪峰 | entertainment | live | `frontend/assets/rooms/zhangxuefeng.webp` |

## 提示词装配：prompt_builder.py

[prompt_builder.py](../../scenes/persona_chat/prompt_builder.py)——**酒馆（tavern）式提示词装配，零额外 LLM 调用**。

| 函数 | 行号 | 说明 |
|------|------|------|
| `compose_lorebook_scan_text(query, history)` | L43 | 世界书扫描窗口：最近 3 轮对话 + 本轮消息（"我们刚才聊的那个XX"类指代也能命中词条） |
| `match_lorebook(...)` | L59 | 世界书条目筛选：`enabled/constant/position/order`、关键词命中、去重排序 |
| `has_tavern_components(character)` | L94 | 判断角色是否带酒馆式组件 |
| `build_character_prompt(...)` | L104 | 角色主 prompt：合并 `role_prompt/personality/scenario/lorebook/examples`，按角色的 `zone` 追加不同语气指令；注入差异化铁律 `persona_voice_directive`（强制"绝对是你不是 AI 助手"） |
| `build_post_history_directive(character, query, scan_text)` | L147 | **后历史指令**：对话历史之后再次注入角色身份/说话风格/lorebook，防止长对话角色漂移 |
| `parse_mes_example(text)` / `iter_example_pairs(...)` / `select_example_pairs(...)` | L171 / L212 / L218 | 把技能包里的示例对话解析成成对消息，并按预算筛选 |
| `build_persona_messages(character, query, *, scan_text, has_history)` | L231 | **一对一专用分条装配**：主任务 / 身份 / 世界书 / 口吻各一条 system，示例对话保持成对 user/assistant（见下） |

两套装配的差别：

- **一对一**走 `build_persona_messages` 分条装配（参考 SillyTavern）：主任务、身份（人设+性格+场景）、命中的世界书、口吻要求分别形成 system 消息；示例对话与近期真实问答都以成对的 `user` / `assistant` 消息带入，早期摘要另作背景；`has_history=False` 时不加「以下是对话记录」分隔条，避免给模型虚假指令。
- **圆桌**用 `build_character_prompt` 生成单条角色身份块，再按 `select_example_pairs` 选成对示例；实际发言记录作为会议资料传入。

消息最终结构（由 `framework/runtime.build_direct_messages` 装配）：

```
[system] 主任务
[system] 身份 / 性格 / 当前场景
[system] 命中的世界书条目（0~4 条）
[system] 口吻要求
[user/assistant] 示例对话（成对，按预算筛选）
[背景] 早期对话摘要（如有）
[user/assistant] 近期真实问答
[user] 本轮提问（+ 检索证据）
[system] 后历史指令（排在最后，再次锚定身份与风格）
```

## 角色卡 IO：card_io.py

[card_io.py](../../scenes/persona_chat/card_io.py)——定义原生 JSON 卡片格式 **`gkrm-card`**，并兼容社区通用 PNG 角色卡（V1/V2/V3）。

| 函数 | 行号 | 说明 |
|------|------|------|
| `export_card(character, background)` | L47 | `CharacterDef` → `gkrm-card` JSON；自建角色导出时自动从 collection 反查背景全文（见 `background_from_collection`），内置角色只导出软设定 |
| `parse_card(data)` | L74 | 校验并清洗导入卡片：格式/版本/name/role_prompt 检查，规范化 lorebook/zone/theme/avatar |
| `background_from_collection(collection)` | L135 | 从 Chroma collection 反查背景全文 |
| `_png_text_chunks(data)` | L160 | 读取 PNG `tEXt/zTXt` 文本块（含解压），PNG 卡互操作的基础 |
| `_st_to_native(card)` | L191 | 社区卡字段 → 原生 `gkrm-card` 映射（system_prompt/description/personality/scenario/mes_example/lorebook） |
| `parse_png_character_card(data)` | L248 | PNG 卡入口：取 `ccv3/chara` 文本块 → base64 解码 JSON → `_st_to_native` |

导入后切块重建知识库，实现完整往返（导出 → 导入 → 可对话）。

## 自建角色持久化：custom_store.py

[custom_store.py](../../scenes/persona_chat/custom_store.py)：

| 函数 | 说明 |
|------|------|
| `load_custom_characters()` | 从 `data/persona_chat/custom/*.json` 加载为 `CharacterDef` dict |
| `save_custom_character(char)` | 按 dataclass 字段落盘 |
| `delete_custom_character_file(char_id)` | 删除角色文件 |
| `generate_custom_id(name)` / `is_valid_custom_id(cid)` | id 生成与校验 |
| `collection_name_for(char_id)` | 自建角色的 collection 命名 |

上限 `max_custom_characters=200`。与内置角色的差别：自建角色带背景知识库（存 Chroma），内置角色语料不随卡分发。

## 角色合成：persona_builder.py

[persona_builder.py](../../scenes/persona_chat/persona_builder.py)——"自建角色"的 LLM 辅助生成链路（对接 `/persona/characters/research`：用户给名字 + 背景说明，可联网搜资料合成人设）：

| 函数 | 说明 |
|------|------|
| `build_persona(...)` | 主入口：网搜 → 合成 → 产出 `CharacterDef` 草稿 |
| `synthesize_persona(...)` | 用 LLM 合成角色设定 |
| `_generate_both(...)` / `_merge_background(...)` | 人设 + 背景双生成 / 合并去重 |

网搜能力来自 [src/web_search.py](../../src/web_search.py)（`web_search_enabled=true` 时）。

## 剧情存档：legend_store.py

[legend_store.py](../../scenes/persona_chat/legend_store.py)——「传奇」模式的存档模型与持久化（引擎在 `framework/legend.py`）：

| 函数/类 | 行号 | 说明 |
|---------|------|------|
| `LegendNPC` / `LegendSave` | L87/L106 | 配角模型 / 存档模型（世界观、主角、配角、状态栏字段、轮次记录） |
| `normalize_fields(raw)` | L213 | 作者定义状态栏字段的规范化（`state` 通用栏 / `only` 主角专属栏） |
| `reset_state(save)` / `sync_state(save)` | L247/L260 | 状态初始化 / 同步 |
| `apply_state_patch(save, patch)` | L286 | 应用状态补丁（白名单 + 类型钳制） |
| `save_legend(save)` / `load_legend(lid)` / `list_legends()` / `delete_legend(lid)` | L372+ | 存档 CRUD（`data/persona_chat/legends/`） |
| `validate_new_save(...)` | L476 | 新建存档校验 |
