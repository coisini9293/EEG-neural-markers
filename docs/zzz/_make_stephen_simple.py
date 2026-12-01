# -*- coding: utf-8 -*-
"""Simplified overview of Stephen design for non-technical reading."""

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

OUT = (
    r"E:\python_project\基于EEG神经标志的音乐风格安抚效应量化研究"
    r"\docs\Stephen方案简化说明_做什么与预期结果.docx"
)


def main() -> None:
    doc = Document()
    section = doc.sections[0]
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(2.5)
    section.right_margin = Cm(2.5)

    style = doc.styles["Normal"]
    style.font.name = "宋体"
    style.font.size = Pt(11)
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    style.paragraph_format.space_after = Pt(6)
    style.paragraph_format.line_spacing = 1.25

    def h(text: str, level: int = 1) -> None:
        hh = doc.add_heading(text, level=level)
        for run in hh.runs:
            run.font.name = "黑体"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")

    def p(text: str, bold: bool = False) -> None:
        para = doc.add_paragraph()
        run = para.add_run(text)
        run.bold = bold
        run.font.name = "宋体"
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        run.font.size = Pt(11)

    def bullet(text: str) -> None:
        para = doc.add_paragraph(text, style="List Bullet")
        for run in para.runs:
            run.font.name = "宋体"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
            run.font.size = Pt(11)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("个体化音乐生成与脑电反馈：方案简化说明")
    r.bold = True
    r.font.size = Pt(16)
    r.font.name = "黑体"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = sub.add_run(
        "讲清楚：研究在做什么、为什么做、预期结果是什么\n"
        "（Stephen 创新设计文档的通俗版；细节以实验A/B/C技术规定为准）"
    )
    rs.font.size = Pt(10)
    rs.font.name = "宋体"
    rs._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    h("一、一句话：现在研究什么")
    p(
        "不是再找“哪种 prompt / 哪种风格的音乐更安抚”，"
        "而是：在游戏之后、每人只能听很少几轮时，"
        "怎么根据已经观察到的问卷（以及合格的脑电），决定下一轮音乐该往哪个声学目标调；"
        "并检验——在已有问卷的前提下，脑电还有没有额外用处。"
    )
    p(
        "计算机要交的核心不是又一个更好的歌曲生成器，"
        "而是一个可换生成后端的“下一首选参控制器”。"
    )

    h("二、为什么要改主线（现实意义）")
    bullet("现实里恢复听音乐常常是固定歌单或事后问卷，很少有人系统回答“下一首怎么根据这个人刚才的反应来改”。")
    bullet("很多脑电工作停在“听完指标变了没”，没有进入“据此决定下一首参数”的决策。")
    bullet("若最后发现“有了问卷再加脑电几乎没增益”，也有价值：能量化脑电在本任务里的边际价值，避免为了显得高科技强行上硬件。")
    p("可能有贡献的方向：个性化短时恢复音乐调节、情感计算/脑机应用的增量检验、可控生成的上游决策与成品核验方法。")

    h("三、整体分三步（实验A → B → C）")
    p("三步必须分开，才能把功劳归对地方。", bold=True)

    h("1. 实验A：生成控制台架（工程）", 2)
    p("做什么：")
    bullet("对比两个生成后端：Suno（商业提示词）与 ACE-Step 1.5（本地、可设 BPM/时长等）。")
    bullet("正式搜索只操纵两维：速度 T（60 / 80 BPM）与力度包络 D（小起伏 / 大起伏）。")
    bullet("成品统一约 60 秒；平均响度对齐；D 用同源音量包络后处理实现两档（不把“整首更响”当成 D）。")
    bullet("每后端、每个 2×2 条件格验收通过 6 首；另做配对曲用于归因。")
    bullet("记录命中率、重试次数、成本（Suno 积分；ACE-Step 用程序生成耗时换算人民币）、非目标特征漂移。")
    p("预期结果 / 结论：")
    bullet("选出真人实验要用的唯一正式后端（不是随机混用两个后端）。")
    bullet("证明 T、D 在成品上可区分、可复现，并知道贵不贵、稳不稳。")
    p("选后端看什么：命中、重试、成本、漂移、60 秒可交付性；书面冻结“选了谁、依据表”。")

    h("2. 实验B：相同历史上的前瞻预测（先看准不准）", 2)
    p("做什么（每位听者）：")
    bullet("每轮：跑酷游戏 3 分钟 → 听前问卷与脑电 → 听 60 秒音乐或静默 → 听后问卷。")
    bullet("固定 6 轮（全员一样）：静默 → 两首歌 → 静默 → 两首歌，四首歌覆盖 2×2（慢/快 × 小/大起伏）。")
    bullet("电脑在揭晓本轮听后问卷之前，只用更早轮次的数据预测“本轮会改善多少”。")
    bullet("比较两套模型开关：V1（主要靠问卷）vs V2（问卷 + 合格脑电）。")
    bullet("比较两种特征输入：实测声学（主报告）vs 提示/目标参数（消融对照）。")
    bullet("另用验收库里的“未见曲”（校准阶段没听过的歌）看能不能迁移到新曲子。")
    p("预期结果 / 结论：")
    bullet("V2 是否比 V1 预测误差更小 → 脑电有没有预测增量。")
    bullet("实测特征是否比提示参数更重要。")
    bullet("对没听过的曲子还能不能估准。")
    p("单轮大约 8–13 分钟，六轮加戴电极大约 1.5–2.5 小时/人；正式人数试跑后再定。")
    p("若 B 结果不好：")
    bullet("可以分析清楚后结束，不做实验C——这是允许的。")
    bullet("但就不能再声称“闭环选曲真的让人恢复更好”；结论停在预测/脑电边际价值。")

    h("3. 实验C：新曲收益与闭环（再看选得值不值）", 2)
    p("做什么：")
    bullet("在 B（或同等共同校准）的历史之后，让策略真正决定下一轮目标，再生成并核验新曲给听者听。")
    bullet("三个策略：V0 群体固定默认；V1 按个人问卷学习选；V2 在同样预算下再加有效脑电。")
    bullet("先“同一套历史、三版各推荐一首新曲并打乱次序试听”；再给 V1/V2 分开探索的机会。")
    bullet("每轮仍是：跑酷 3 分钟 → 测量 → 60 秒 → 听后；只有核验通过的歌才计入收益。")
    p("预期结果 / 结论：")
    bullet("相对 V0，V1 能不能提高新曲的问卷改善（个体学习有没有用）。")
    bullet("相对 V1，V2 能不能再提高（脑电对选曲收益有没有用）。")
    bullet("若 V2 和 V1 经常选同一块目标区，即使预测变好，也只能说“预测增益”，不能说“选曲决策变了”。")

    h("四、和闭环大图的关系（B/C 各盖住哪一块）")
    bullet("实验B：播放与问卷/脑电/静默 + “个体响应双输出模型”的预测准不准；基本不测“选完再生成下一首”。")
    bullet("实验C：几乎整条闭环——模型更新 → 选下一轮目标 → 生成核验 → 再播放 → 比实际收益。")
    bullet("蓝色“音乐生成器”在真人阶段只用正式后端；选哪个后端是实验A的事。")

    h("五、几个容易混的词（对照问答）")
    p("V1 / V2：同一类预测/决策模型的两个版本。V1 关“问卷与脑电”的共用；V2 打开，让合格脑电能帮主观预测。不是两个无关的大模型，也不是两个生成后端。")
    p("两种输入：同一首歌上，声学特征 x 用“请求的目标参数”还是“播放文件测出来的参数”。主结论用实测输入。")
    p("未见曲：验收库里、该听者校准阶段还没听过的歌，用来检验迁移，不是校准那四首。")
    p("B/C 会不会把 Suno 和 ACE-Step 随机混播？不会。A 对比选一个，B/C 全程统一。")
    p("文档为何先不写死人数 N？因为要试跑看效应大小、疲劳和脑电作废率后再定；论文里 N 仍然重要，正式开跑前必须冻结。")

    h("六、预期结果总表（成功 / 一般 / 失败分别意味着什么）")
    p("实验A", bold=True)
    bullet("成功：至少一个后端能稳定交出可区分的 T/D、60 秒成品，成本可接受 → 锁定正式后端。")
    bullet("不理想：命中靠大量重试或漂移严重 → 先修生成/后处理/容差，不进入真人主戏。")
    p("实验B", bold=True)
    bullet("成功：实测输入下 V2 明显优于 V1，且未见曲也不塌 → 支持“脑电有预测增量”，值得做 C。")
    bullet("一般：V1 可用但 V2≈V1 → 问卷版够用；可报告脑电边际接近零，C 可缩小或取消。")
    bullet("失败：预测整体不准 / 不能迁移 → 分析原因后可结束；不宜强行用闭环收益讲故事。")
    p("实验C", bold=True)
    bullet("成功：V1 优于 V0，且/或 V2 优于 V1（问卷主终点）→ 个体学习与（可选）脑电选曲收益成立。")
    bullet("不理想：只有预测好、选区总相同 → 贡献停在预测，不宣称决策增益。")
    bullet("失败：生成核验拖垮或收益无 → 按文档先修工程，或评估保持问卷版策略。")

    h("七、你现在手里的正式条款文档")
    bullet("总设计：docs/Stephen_个体化音乐生成与脑电反馈创新设计.docx")
    bullet("实验A：docs/实验A_Suno与ACE-Step生成控制台架技术规定.docx")
    bullet("实验B：docs/实验B_相同试听历史上的前瞻预测技术规定.docx")
    bullet("实验C：docs/实验C_新曲收益和闭环迭代技术规定.docx")
    bullet("本说明：通俗总览；若与技术规定冲突，以技术规定与总设计原文为准。")

    h("八、给自己看的最短总结")
    p(
        "A 解决“歌能不能按参数做出来、用哪家生成器”；"
        "B 解决“根据历史能不能猜准下一轮主观改善、脑电有没有用”；"
        "C 解决“按模型选完再生成，听者是否真的恢复更好”。"
        "先 A，再 B；B 不好可以不做 C；C 成功才谈完整闭环收益。"
    )

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
