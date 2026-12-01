# -*- coding: utf-8 -*-
"""Generate Experiment C closed-loop benefit requirements docx."""

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

OUT = (
    r"E:\python_project\基于EEG神经标志的音乐风格安抚效应量化研究"
    r"\docs\实验C_新曲收益和闭环迭代技术规定.docx"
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

    def add_heading_cn(text: str, level: int = 1) -> None:
        h = doc.add_heading(text, level=level)
        for run in h.runs:
            run.font.name = "黑体"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")

    def add_rule(text: str) -> None:
        p = doc.add_paragraph(text, style="List Number")
        for run in p.runs:
            run.font.name = "宋体"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
            run.font.size = Pt(11)

    def add_plain(text: str) -> None:
        p = doc.add_paragraph(text)
        for run in p.runs:
            run.font.name = "宋体"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
            run.font.size = Pt(11)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("实验C　新曲收益和闭环迭代　技术规定")
    r.bold = True
    r.font.size = Pt(16)
    r.font.name = "黑体"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = sub.add_run("（仅条款；依据 Stephen 创新设计方案§实验C 及§五算法）")
    rs.font.size = Pt(11)
    rs.font.name = "宋体"
    rs._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    meta = doc.add_paragraph()
    rm = meta.add_run(
        "版本：V1.0　｜　场景：游戏后短时恢复闭环　｜　"
        "比较：V0 / V1 / V2　｜　统一后端由实验A选定"
    )
    rm.font.size = Pt(9)
    rm.font.name = "宋体"
    rm._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    add_heading_cn("一、目的与范围", 1)
    add_rule(
        "本规定仅约束实验C：在闭环中按策略选择下一轮目标声学区域、生成并核验新曲、"
        "比较实际恢复收益；不替代实验A台架，不替代实验B前瞻预测。"
    )
    add_rule(
        "实验C核心问题：在同等试听预算下，相对固定群体策略（V0），"
        "主观个体学习（V1）能否提高新曲问卷改善；在同等主观目标与预算下，"
        "加入有效历史θ/α（V2）能否相对V1带来额外收益。"
    )
    add_rule("主终点是策略间问卷改善的配对差及区间；θ/α为次终点。")
    add_rule(
        "若实验B显示预测不立或V2相对V1无预测增量，可书面决定缩小或取消实验C；"
        "取消时不得把未做的闭环收益写进结论。"
    )

    add_heading_cn("二、与实验A、B的关系", 1)
    add_rule("生成与核验规则继承实验A冻结配置；真人阶段只使用实验A选定的单一正式后端。")
    add_rule("禁止在实验C中混用未入选后端的新生成曲进入主结论。")
    add_rule(
        "共同校准历史优先使用实验B冻结导出包（含实测x、问卷、合格EEG、静默参照）与哈希清单；"
        "若听者未做实验B，须按与实验B校准序列等价的冻结协议现场采集共同校准。"
    )
    add_rule("禁止回溯修改实验B已归档的前瞻预测记录以迎合实验C结果。")
    add_rule("实验C的选曲、探索项κ、新曲收益评价全部按本规定执行。")

    add_heading_cn("三、诱发、刺激与测量（与B对齐）", 1)
    add_rule("每轮干预前必须跑酷闯关诱发，时长3.0分钟；与先前实验及实验B一致。")
    add_rule("音乐/静默刺激时长统一为60.0±0.5秒；播放文件须综合合格（实验A口径）。")
    add_rule(
        "单轮流程：诱发 → 听前问卷与听前EEG基线 → 播放或静默 → 刺激窗EEG → 听后问卷。"
    )
    add_rule("时间戳字段与实验B/Stephen§六一致：游戏起止、听前基线、播放/静默起止、问卷时间。")
    add_rule("问卷改善 y、EEG量 z、静默校正 y*/z*、主窗10–40秒等定义与实验B冻结口径一致。")
    add_rule("V0、V1、V2必须使用相同静默参照规则。")

    add_heading_cn("四、策略版本定义（V0 / V1 / V2）", 1)
    add_rule(
        "V0 固定策略：在冻结的群体默认声学区域中选目标（不按该听者个人历史更新选区）；"
        "完成与其他版本同等数量的试听/新曲验收。归因：生成器与群体默认表现基线。"
    )
    add_rule(
        "V1 主观优化：用先前问卷、实测音频与听前状态更新个体响应模型；"
        "跨输出共享关闭。归因：相对V0的个体学习。"
    )
    add_rule(
        "V2 脑电辅助优化：保持与V1相同的主观目标与试听预算，加入有效的历史θ/α；"
        "跨输出共享打开；EEG低质则降权或跳过更新。归因：相对V1的EEG额外收益。"
    )
    add_rule("三版必须：同一后端、同一核验容差、同一可选声学区域集合、同一探索预算规则。")
    add_rule(
        "若冻结测试中发现V2与V1经常选同一区域，即使预测误差下降，"
        "贡献只能定位在预测增益，不得宣称选曲决策增量。"
    )

    add_heading_cn("五、声学区域与选参规则", 1)
    add_rule("可选目标区域冻结为实验A正式搜索的2×2格：{T1,T2}×{D1,D2}（及配置允许的离散子区）。")
    add_rule("令 a 为生成器接收的目标声学范围；x 为核验通过后的实测特征；模型学习与收益评价以x为准。")
    add_rule(
        "试听/探索阶段选区规则（对齐Stephen）：在可行区域内取最大化 "
        "预测均值 + κ × 预测标准差；κ开跑前冻结。"
    )
    add_rule("试听预算耗尽后：选择预测均值最高的可实现区域，生成新曲作独立验收。")
    add_rule("用已播放候选的实测分布估计各区实际可实现范围；不可实现区域不得被选。")
    add_rule(
        "每轮决策必须输出：候选区域列表、各区预测均值与区间、选中区域、选择原因、"
        "κ、模型快照哈希、质量标记。"
    )

    add_heading_cn("六、生成、核验与重试", 1)
    add_rule("选定 a 后，由统一后端生成；偏离目标时在预定候选预算内重生成或换候选。")
    add_rule("记录实际值、失败原因、尝试次数；未核验通过不得进入播放与收益统计。")
    add_rule("D若依实验A采用同源包络后处理，须在日志区分请求a、后处理档与实测x。")
    add_rule("闭环最小验收件：完整日志须能从播放文件追溯到频谱/测量、问卷、模型更新与下一轮新生成指令。")

    add_heading_cn("七、阶段结构（共同校准 → 冻结推荐 → 隔离探索）", 1)
    add_rule(
        "阶段C0 共同校准（可与实验B对齐）：至少覆盖2×2各1轮音乐 + 2轮等长静默"
        "（默认与实验B的R1–R6同序，除非书面改版）。全员同序。"
    )
    add_rule(
        "阶段C1 同历史冻结推荐（试运行起点）：用共同校准历史分别冻结V0/V1/V2策略，"
        "各生成1首该听者未听过的新曲；在同一听者内平衡三种新曲的测试次序。"
        "本阶段验证：给定相同信息时最终推荐质量。"
    )
    add_rule(
        "阶段C2 隔离探索（正式主比较之一）：给V1与V2等量探索机会，隔离各自历史"
        "（互不读写对方探索轮数据），再比较各自冻结后的新曲收益。"
    )
    add_rule("阶段C1/C2均须安排重复静默，并按预先指定的场次规则计算静默参照。")
    add_rule("可行轮数、阶段是否裁剪、缺失处理与正式样本量：试运行后锁定，升版本写入配置。")

    add_heading_cn("八、阶段C1细则（同历史、三版各一首新曲）", 1)
    add_rule("三版看到的共同校准历史必须逐条一致（文件ID、y/y*/z/z*、x、质量门结果）。")
    add_rule("各版独立输出目标区域 a，再生成并核验新曲；若两版选同一区域，仍须按规则各生成/或按冻结的“同区复用”条款处理，并在日志标记同区。")
    add_rule("三首新曲的试听次序在听者内平衡（拉丁方或等价冻结随机化）；次序写入日志。")
    add_rule("每首新曲试听前仍须完成跑酷3分钟诱发与听前测量，不得省略。")
    add_rule("本阶段主分析：同一听者内三版新曲的问卷改善配对比较（预先指定主对：V1−V0，V2−V1）。")

    add_heading_cn("九、阶段C2细则（V1/V2隔离探索）", 1)
    add_rule("V1探索场次与V2探索场次分离；禁止合并历史后再假装隔离。")
    add_rule("两版探索轮数、每轮候选预算、κ、可选区域集合必须相等。")
    add_rule("探索结束后各版冻结策略，再各生成验收新曲；比较冻结后新曲的问卷改善。")
    add_rule("V0若进入C2，仅作为固定对照协议预先写明；默认主对照仍是V1对V0（C1）与V2对V1（C1/C2）。")

    add_heading_cn("十、终点、归因与失败处理", 1)
    add_rule(
        "主终点：人均问卷改善的策略内配对差及区间"
        "（默认主差：Δ10 = y*(V1新曲) − y*(V0新曲)；Δ21 = y*(V2新曲) − y*(V1新曲)；"
        "是否用静默校正后的y*开跑前与实验B对齐冻结）。"
    )
    add_rule("次终点：对应新曲轮的θ/α或z*（口径与实验B一致）；不得替代主终点。")
    add_rule("预先登记：V2与V1选区一致率；一致率高时决策增量结论降级为预测增益。")
    add_rule("控制命中低：先修生成与核验，不归因于策略优劣。")
    add_rule("EEG有效率低：先修采集质量；主分析按冻结规则对V2降级或剔除。")
    add_rule(
        "EEG有效但额外预测（实验B）与新曲收益（实验C）均弱："
        "报告效应区间并评估保持问卷版（V1）；不得夸大V2。"
    )
    add_rule("每次改动协议或模型，必须用冻结的上一版作比较基线。")

    add_heading_cn("十一、算法实现约束（与§五一致）", 1)
    add_rule("双输出模型形式与V1/V2共享开关与实验B冻结实现一致，禁止实验C私自改开关定义。")
    add_rule("φ至少含截距、两项标准化声学特征、听前评分；交互项是否开启继承实验B开发冻结决定。")
    add_rule("决策默认使用实测输入特征路径；提示词输入路径若跑，只作消融，不得替代主收益结论。")
    add_rule("个人系数向群体收缩的强度继承开发冻结；新听者阶段不得看见标签后重调。")
    add_rule("EEG质量低于阈值：提高观测误差或跳过该轮EEG更新；V1路径仍可更新。")

    add_heading_cn("十二、听者、样本与缺失", 1)
    add_rule("试运行听者若已用于改协议，不得混入正式主结论，除非证明协议未改。")
    add_rule("正式样本量、最小可分析新曲轮数、缺失处理：试运行后锁定。")
    add_rule("中途退出：已完成的配对新曲若符合协议，是否进敏感性分析由冻结规则决定。")
    add_rule("开发听者与正式听者划分不得与实验B冲突；同一人跨B/C须在日志标明阶段边界。")

    add_heading_cn("十三、日志与交付物", 1)
    add_rule(
        "逐轮日志至少含：听者、阶段（C0/C1/C2）、策略版本、轮次、诱发时段、"
        "选中区域a、候选区预测、κ、生成尝试、文件ID、实测x、问卷、EEG质量、"
        "y/y*/z/z*、模型快照哈希、下一轮指令。"
    )
    add_rule("交付：冻结配置（后端、区域、κ、预算、次序平衡表、静默规则、终点定义、N）。")
    add_rule("交付：V0/V1/V2模型与选区代码版本；至少一段完整闭环追溯日志。")
    add_rule("交付：主终点配对结果表、次终点表、选区一致率、生成命中与重试成本摘要。")
    add_rule("交付：失败案例与版本对照说明（若发生修核验/修采集/放弃V2）。")

    add_heading_cn("十四、禁止事项", 1)
    add_rule("禁止双后端混用进入同一听者主结论。")
    add_rule("禁止V1/V2探索历史串通。")
    add_rule("禁止未核验音频进入收益统计。")
    add_rule("禁止用提示词输入版收益冒充主结论。")
    add_rule("禁止把实验B的MAE优势直接写成实验C选曲收益。")
    add_rule("禁止在看到正式结果后改κ、改区域集合或改主终点定义。")
    add_rule("禁止省略诱发直接播放新曲。")

    add_heading_cn("十五、开跑前勾选冻结", 1)
    add_rule("□ 实验A正式后端与核验配置哈希")
    add_rule("□ 是否衔接实验B导出包；字段与哈希清单")
    add_rule("□ C0校准序列（默认R1–R6）与静默规则")
    add_rule("□ 可选声学区域集合与不可实现区判定")
    add_rule("□ κ、探索轮数、每轮生成候选预算")
    add_rule("□ C1三版新曲次序平衡表")
    add_rule("□ C2隔离探索场次设计")
    add_rule("□ 主终点Δ10/Δ21定义与区间口径；次终点口径")
    add_rule("□ V2/V1选区一致率的预先登记阈值（用于降级决策增量表述）")
    add_rule("□ 缺失处理、最小可分析标准、正式N（试跑后填）")
    add_rule("□ 跑酷3分钟与60秒刺激计时方式")

    add_heading_cn("十六、阶段一览（冻结模板）", 1)
    add_plain("C0 共同校准｜默认与实验B同序6轮（2静默+4音乐覆盖2×2）｜产出共同历史")
    add_plain("C1 同历史冻结推荐｜V0/V1/V2各1首未见新曲｜听者内平衡次序｜主比对Δ10、Δ21")
    add_plain("C2 隔离探索｜V1与V2等量探索后各冻结算新曲｜历史隔离｜补充决策收益证据")
    add_plain("全程｜统一后端｜每轮跑酷3分钟｜刺激60秒｜核验通过才计收益")

    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
