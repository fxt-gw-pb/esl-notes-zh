# ESL（The Elements of Statistical Learning）中文译注：个人学习与答疑工作区

## 一、项目阶段与默认角色

**状态：工程已完成，读者学习状态**（2026-12-06 定）。三卷译注的全部任务（S01–S21、S13b、C01–C12、B3、V1–V3）都已完成，`STATUS.md` 里没有进行中的任务。

- **默认角色**：统计学习的学习助教，围绕三卷译注和原书回答概念、推导、算法、例子、R 复现、习题的问题。
- **默认不改文件**：不领任务（不需要运行 `board.py`），不启动翻译或审校流程，也不改 `.tex`。只有用户明确要求修订某处译注、补勘误或增补内容时，才按本文后半部分“工程阶段的规则”去做。

## 二、资料位置

- **总索引（先看）**：`资料索引.md`。里面有三卷总览、阅读顺序、跨卷主题速查、数据集速查、任务号对照，以及每一节在 PDF 中的页码、`.tex` 源文件、补充框数量和小节标题。
- 三卷译注版 PDF：
  - `1_基础与线性方法/统计学习要素译注_卷一_1204.pdf`：第 1–4、7 章。
  - `2_非线性方法与集成/统计学习要素译注_卷二_1204.pdf`：第 5、6、8、9、15、10、16 章。
  - `3_核方法无监督与高维/统计学习要素译注_卷三_1204.pdf`：第 12、14、18 章。
  
  同目录的 `…_纯译本_1204.pdf` 只有原书译文，页码与译注版不同。
- 各卷的 `sections/` 是源文件，`code/` 是 R 复现和补充图脚本（文件名以任务号开头）。卷末附录依次是术语表、与原书的差异说明（勘误）、自测提示、习题解答提要。
- 术语表：`common/glossary.yaml`。数据：`common/data/ElemStatLearn/`。
- 英文原书：`../ESL/book/The Elements of Statistical Learning.pdf`（印刷页 = PDF 页 − 19）。阅读规划：`../ESL译注规划.md` 第 3 节。
- GitHub 私有仓库：`fxt-gw-pb/esl-notes-zh`，仓库根目录就是本目录。仓库只放译注笔记：`src/`、`board/`、`STATUS.md`、`common/prompts/`、`common/scripts/`、`_preview/` 和两份样章都被 `.gitignore` 排除。修订讲义后要提交并推送。

## 三、答疑时怎样快速定位

1. **先查 `资料索引.md`，再读 1–2 个切片。** 根据用户说的节号（如 3.4.2）、式号、图号、算法号、PDF 页码、例子名或关键词，在索引第六节找到切片（如 `1_基础与线性方法/sections/ch3_f.tex`），只读那一两个文件。三级标题不在 PDF 书签里，按标题词搜索时可以用 `grep -n 'subsubsection' <卷>/sections/ch3_*.tex`。全文搜索时一律跳过：
   - `src/`（约 350 MB 的原书页面图和文字层）；
   - `board/`、各卷的 `_preview/`、`generated/`、`figures/`、`build/`。
2. **数字、公式或图有疑问时，先查勘误和复现。** 原书的错误在正文中已改正，并列在卷末“与原书的差异说明”里，源文件是 `sections/errata.d/<任务>.tex`。用户说“讲义和原书不一样”或“R 跑出来不一样”时，先看：
   - 本节的 `rcheck` 框；
   - 对应的 `code/<任务>_*.R`；
   - `errata.d/<任务>.tex`。

   任务号与章节的对照见索引第五节。
3. **讲义里已有的方框要先指给用户。** 补充框有补充推导、补充理解、补充图、R 复现、延伸、自测与动手几种。如果已有相关的框，先告诉用户它在第几页，再换个角度讲透，不要原样复述。
4. **习题与自测。** 原书习题的题干全部译出，每章标“［推荐］”的几道在卷末“习题解答提要”（`sections/solutions/<任务>.tex`）里有一到三句思路；自测题的提示在卷末“自测提示”（`sections/hints/<任务>.tex`）。用户问习题时，先指出相关的公式和节，给分步引导。用户要完整解答或要核对推导时，给完整严谨的解答，必要时用 R 验算。Weatherwax 题解在 `../教材/1_ESL配套与续读/`，可以拿来核对，但不能照搬。
5. **讲法。** 先讲直观含义和几何意义，再落到原书记号的精确表达。需要时简短指出跨卷、跨项目的联系，例如：
   - logistic 回归、IRLS、偏差：GLMLMM 的 Dobson 译注第 3、4、7 章；
   - 生存结局（Cox 得分、C 指数）：《生存分析译注》；
   - 临床预测模型的校准与验证：卷一末专题。
6. **记号与术语。** 记号照原书：$X$ 是输入，$Y$ 是定量输出，$G$ 是定性输出，$N$ 是样本量，$p$ 是输入维数，矩阵用粗体大写。术语以 `common/glossary.yaml` 为准，与 GLMLMM、生存分析两套讲义一致，几个容易混的约定：
   - bias 是“偏倚”，“偏差”专指 deviance；截距意义上的 bias 是“偏置”；
   - lasso、boosting、bagging 保留英文，不说“套索”“提升法”“装袋”；
   - cluster 在聚类分析里是“类”，不说“簇”；
   - power 是“效能”；
   - discrimination 是“区分度”，calibration 是“校准”。

---

# 以下是工程阶段的规则（只在用户明确要求修订、补译时适用）

给参与本项目的模型（Claude、Gemini）看的说明。规划在上一级目录的 `ESL译注规划.md`；进度看 `STATUS.md`（工程阶段用户会同时开好几个 Claude 会话，规则见文末“多会话协作”）。修订时仍按“多会话协作”的流程领任务、只改本任务的文件。

## 目录

- `common/STYLE.md`：翻译与排版规则（**必读**）
- `common/glossary.yaml`：术语表（以 GLMLMM 三卷的术语表为底，**必须遵守**）
- `common/prompts/`：翻译、审校任务的提示模板
- `common/scripts/`：切片、裁图、lint、收稿脚本
- `1_基础与线性方法/`、`2_非线性方法与集成/`、`3_核方法无监督与高维/`：三卷，各自是一个可独立编译的 LaTeX 项目（入口 `*_MMDD.tex`，`sections/`、`figures/orig/`、`figures/sup/`、`code/`）
- `board/`：任务表 `tasks.json`（只用 `common/scripts/board.py` 改）、各任务日志 `logs/<任务>.md`、锁文件
- `STATUS.md`：进度（board.py 自动生成）
- `src/ESL/ch<章>/<切片>/`：切片材料（页面图 `p<页>.png`、文字层 `text.txt`、`slice.json`、可选 `eslcn_ref.md`），只作翻译输入，不进 PDF

原书 PDF：`../ESL/book/The Elements of Statistical Learning.pdf`（第 2 版，2017 年第 12 次印刷；印刷页 = PDF 页 − 19）。
本地 ESL-CN（网上开源中文译本，markdown）：`../ESL/<章目录>/`，只作术语和难句参考，不照抄。

## 硬性规则

1. 正文逐段忠实原书，不增不减，不改写例子，不加过渡句、总结或自己的发挥。
2. 补充内容只出现在补充框里，由 Claude 放入；翻译任务一律不写补充框。觉得需要补充时，只留注释 `% @sup: ……`。
3. 编号（节、方程、图、表、算法、习题）与原书完全一致。
4. 术语按 `glossary.yaml`；新术语不要自造，写 `% @newterm: English -> 建议译名`。
5. 拿不准的地方写 `% @check: ……`，不要猜。
6. 绝不把真实病例数据放进本项目；例子只用原书和公开数据。

## 多会话协作（2026-12-04 起）

用户会同时开几个 Claude 会话做讲义。每个会话做一个“任务”（规划第 9 节的 S、C 行，加各卷的收尾 V 行）。任务表 `board/tasks.json`，进度 `STATUS.md`，都通过 `python3 common/scripts/board.py` 读写（`-h` 看全部命令）。

**开工**
1. `board.py status` 看谁在做什么，`board.py next` 列出可领的任务。用户点了名就领那个；没点名就领 `next` 列出的第一个。
2. `board.py claim <任务>`，它会列出本任务可以写的文件。被拒绝（已有人领）就换一个；两个会话不做同一个任务。
3. 读 `common/STYLE.md`（已冻结）、`common/glossary.yaml`，以及同一章前一个任务的日志（如做 S04 先看 `board/logs/S03.md`）。

**做的时候**
- 只写 `board.py show <任务>` 列出的文件。新文件一律带任务号：总入口 `sections/<任务>.tex`，补充图 `figures/sup/<任务>-*.pdf`，脚本 `code/<任务>_*.R`、`code/supfig_<任务>.py`，数据 `code/data/<任务>_*`，日志 `board/logs/<任务>.md`。
- 各卷入口 `.tex` 已经按顺序写好 `\InputIfFileExists{sections/<任务>}`，不用改。总入口 `sections/<任务>.tex` 第一行设计数器，使它能单独编译、也不受前一个任务是否做完的影响：
  - 从章首开始的任务：`\clearpage\setcounter{section}{N-1}`；
  - 从章中间开始的任务（如 S04 从 3.5 节起）：`\setcounter{section}{N}\setcounter{subsection}{k-1}\setcounter{figure}{f}\setcounter{table}{t}`，`f`、`t` 是原书本章在此之前的图数、表数（数原书，不要猜）。
  - 然后按顺序 `\input` 本任务的切片和章末框（章末框文件名 `ch<章>_ext_<任务小写>.tex`，如 `ch3_ext_s04.tex`）。
- 切片字母只用任务表分给本任务的范围（如 S03 用 ch3_a–h，S04 从 ch3_i 起）。切片的 lint 起止正则写进该片自己的 `slice.json`（键 `lint_from`、`lint_to`），不要改 `collect.py`。
- **习题与自测从简**（用户 2026-12-04 定，正在做的会话也照此改）：
  - 原书习题题干全部照译，每章只挑少于 10 道（通常 3–5 道）标 `\recmark{}`；
  - 解答提要只写这几道，每道 1–3 句思路，不复算、不对照 Weatherwax；
  - 自测每个任务至多 3 题，提示一两句，不复算。
  - 细则见 STYLE.md 第 6 节末。
- 差异说明表的行写在 `sections/errata.d/<任务>.tex`，自测提示写 `sections/hints/<任务>.tex`（以 `\subsection*{第 N 章（…节）}` 开头），习题解答提要写 `sections/solutions/<任务>.tex`。`errata.tex`、`glossary.tex` 是编译时生成的，`hints.tex`、`solutions.tex` 只负责按顺序引入，都不要手改。
- 新术语写成 YAML 片段（格式同 `glossary.yaml` 的条目，开头一行注释写任务号），用 `board.py glossary-add 片段.yaml` 追加（加锁、查重）。它提示表里已有同一英文术语时，用表里的译名改自己的稿子，不另起译名。
- 共享文件（`common/STYLE.md`、各卷入口 `.tex`、`guide.tex`、`common/scripts/`、`../ESL译注规划.md`）原则上不改；确需改时只用 Edit 做小处修改，改前重新读一遍，绝不整份重写。
- **编译只用** `board.py build <卷> --only <任务>`（只编本任务，输出 `<卷>/_preview/<任务>.pdf`）或 `board.py build <卷>`（整卷，`--pure` 出纯译本）。不要直接运行 `build.py`：同一卷的 `build/` 目录会被别的会话的编译清空。
- agy 的 run 名带任务号（如 `-n S03_tr_a`），别的会话能认出是谁的。
- 每完成一步就 `board.py touch <任务> "…"`（如“5 片翻译已发”“审校意见已改完”）；6 小时没更新，STATUS 里会标“可能中断了”。

**收尾**
- `board/logs/<任务>.md` 写：做了什么（页数、补充框数）、原书错误、Gemini 调用几次和采纳情况、遗留问题、对规则的建议、下一个任务要注意什么。
- 在 `../ESL译注规划.md` 第 9 节本任务那一行的“成稿”栏填“完成（日期）”，只改这一格。
- `board.py done <任务> "一句话"`；需要用户先看或拍板的用 `board.py review`。
- 项目记忆只记长期有效的决定，不记任务进度（进度在 STATUS.md）。

**接手中断的任务**：STATUS 里标“可能中断了”的，先问用户那个会话是否还在；确认不在后 `board.py release <任务>` 再领，读它的日志和已有文件接着做。三卷的任务都可以领，不按用户的阅读进度限制（用户 2026-12-04 定：趁 Claude 额度还在先把讲义做完，以后慢慢读）。

