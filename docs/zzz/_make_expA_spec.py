# -*- coding: utf-8 -*-
"""Generate Experiment A generation-bench requirements docx (Suno + ACE-Step 1.5)."""

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

OUTS = (
    r"E:\python_project\基于EEG神经标志的音乐风格安抚效应量化研究"
    r"\docs\实验A_Suno与ACE-Step生成控制台架技术规定.docx",
    r"E:\python_project\基于EEG神经标志的音乐风格安抚效应量化研究"
    r"\docs\zzz\实验A_Mustango生成控制台架技术规定.docx",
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
        heading = doc.add_heading(text, level=level)
        for run in heading.runs:
            run.font.name = "黑体"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")

    def add_rule(text: str) -> None:
        paragraph = doc.add_paragraph(text, style="List Number")
        for run in paragraph.runs:
            run.font.name = "宋体"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
            run.font.size = Pt(11)

    def add_plain(text: str) -> None:
        paragraph = doc.add_paragraph(text)
        for run in paragraph.runs:
            run.font.name = "宋体"
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
            run.font.size = Pt(11)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_run = title.add_run("实验A　生成控制台架与配对曲例　技术规定")
    title_run.bold = True
    title_run.font.size = Pt(16)
    title_run.font.name = "黑体"
    title_run._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_run = sub.add_run("（仅条款；双后端对比；验收以成品实测为准）")
    sub_run.font.size = Pt(11)
    sub_run.font.name = "宋体"
    sub_run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    meta = doc.add_paragraph()
    meta_run = meta.add_run(
        "版本：V2.1　｜　生成后端：Suno 与 ACE-Step 1.5　｜　"
        "依据：Stephen创新设计方案§实验A"
    )
    meta_run.font.size = Pt(9)
    meta_run.font.name = "宋体"
    meta_run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    add_heading_cn("一、目的与范围", 1)
    add_rule("本规定仅约束实验A（生成控制台架与配对曲例），不替代人体试听实验B/C的方案。")
    add_rule(
        "本实验目标：在固定音乐任务下，对比 Suno（文本提示流程）与 ACE-Step 1.5（本地结构化可控后端），"
        "验证两档速度（T）与两档力度包络（D）在成品音频上是否可区分、可复现，并分开记录目标命中、重试、成本与非目标漂移。"
    )
    add_rule("本实验不回答“哪种prompt更安抚”；安抚效应评价不在本规定范围内。")
    add_rule(
        "真人实验（若后续开展）对V0/V1/V2必须统一同一后端与同一验收流水线，"
        "不得中途更换；本台架的双后端对比结果用于选择正式后端。"
    )
    add_rule("本规定取代此前以 Mustango 为结构化后端的实验A条款。结构化后端为 ACE-Step 1.5；力度仍用同源包络后处理，不改为模型原生力度。")
    add_rule("和声张力是设计中的第五维扩展。本台架不搜索、不操纵、不把张力句写进提示词。")

    add_heading_cn("二、后端对比总则", 1)
    add_rule("生成后端必须同时跑通并对照报告：Suno 与 ACE-Step 1.5；不得只报告单一后端作为台架结论。")
    add_rule("两后端使用同一套：音乐任务定义、2×2条件、候选预算规则、特征提取/测量管线、目标命中口径、漂移口径。")
    add_rule(
        "下列六项必须分列，禁止并成一个“综合分”："
        "①原始命中（后处理前）；②最终通过率（综合合格）；③重试次数；"
        "④单位候选成本；⑤单位通过成本；⑥非目标漂移。"
    )
    add_rule("禁止把 Suno 与 ACE-Step 样本混入同一命中率或成本分母；分后端制表后再做并列对比。")
    add_rule(
        "Suno 按现行提示词流程生成。ACE-Step 1.5 使用公开权重本地部署，"
        "检查点写入配置（例如 ACE-Music/Ace-Step1.5 或其书面指定的 v1.5 变体）。"
    )
    add_rule("Suno 版本号与 ACE-Step 的变体名、权重路径、文件哈希必须写入冻结配置。")
    add_rule(
        "ACE-Step 台架调用冻结为：task_type=text2music，batch_size=1，"
        "duration、bpm、keyscale、timesignature 全部显式传入。"
        "thinking、use_cot_metas、use_cot_caption、use_cot_language、use_cot_lyrics 全部为 false。"
        "禁止让语言模型补写或改写速度、调性、拍号、时长或提示词。"
    )

    add_heading_cn("三、成品音频时长（统一60秒）", 1)
    add_rule("两后端最终入库与测量的播放文件时长统一为60.0±0.5秒。")
    add_rule(
        "ACE-Step 1.5 使用原生参数 duration=60 一次生成。"
        "该模型支持约10秒至600秒，60秒是直接生成长度，不是短片段拼接出来的长度。"
    )
    add_rule(
        "ACE-Step 单次输出越出60.0±0.5秒：该次尝试因时长失败，在预算内重生成。"
        "禁止循环、拼接、重复粘贴来凑满60秒后再标通过。"
    )
    add_rule(
        "Suno 长于60.5秒时，只允许按冻结的乐句边界截成60.0±0.5秒。"
        "截取起点、终点、是否截断乐句、听感上的重复次数必须写入该首日志。"
        "短于59.5秒的 Suno 候选判时长失败，禁止循环补长。"
    )
    add_rule("乐句边界规则在预试后冻结：以哪一档结构（乐句、小节或平台段落标记）为界，写进配置。正式台架不得临时改切点。")
    add_rule("每首校验成品文件时长；越出60.0±0.5秒不得标为通过。")

    add_heading_cn("四、成本（没有第二种算法）", 1)
    add_plain("本节的名词只按下列定义使用。播放文件的60秒不是成本时长。")
    add_rule(
        "一次尝试：ACE-Step 为一次 batch_size=1 的生成调用，最多产出1个母版音频。"
        "Suno 为平台上的一次提交；该次实际扣掉的积分全部算这一次，不论返回几首、通过几首。"
    )
    add_rule(
        "一个候选：一次尝试返回的每一个音频文件。Suno 一次提交返回几首，候选数就是几首；"
        "ACE-Step 按本规定每次1个候选。后处理不产生新的尝试，也不产生新的候选。"
    )
    add_rule(
        "一个母版：时长合格且速度已合格、尚未做力度包络的音频。"
        "同一母版可以导出 D1 与 D2 两个播放文件。速度不合格的文件不是母版，只能重生成。"
    )
    add_rule(
        "gen_wall_time_sec 只记在母版所属的那一次 ACE-Step 尝试上："
        "从该次调用开始，到60秒母版文件写完为止。不含力度包络，不含 LUFS。"
        "由程序自动计时，禁止手填。同时记录 GPU 型号、变体名、inference_steps、"
        "实际生效的 guidance_scale、shift、seed。"
    )
    add_rule(
        "post_wall_time_sec 按每个播放文件另记：只含该文件的力度包络和整体增益。"
        "不得把母版的 gen_wall_time_sec 抄到 D1 和 D2 上各算一次。"
    )
    add_rule(
        "ACE-Step 生成费用（元）= 该次尝试的 gen_wall_time_sec / 3600 × 冻结的 AutoDL 每小时单价。"
        "该母版的 D1、D2 共用这一笔，只计一次。失败尝试的生成费用计入该格总成本。"
    )
    add_rule(
        "每个播放文件的后处理费用（元）= 该文件 post_wall_time_sec / 3600 × 同一单价。"
        "预试若证明后处理中位耗时短于1秒，配置可写明后处理费用按0计，但 post_wall_time_sec 仍必须留下。"
    )
    add_rule(
        "Suno 的积分单价、一次提交扣多少积分、一次提交返回几首，写入冻结配置后再算正式成本。"
        "正文不采用“大约1000积分=5美元”这类未冻结近似。"
        "一次尝试的美元成本 = 该次实际扣除积分 / 配置中的积分兑美元。"
        "格子总成本 = 该格每一次尝试的美元成本之和，含失败提交。"
        "可以另记分摊额 = 该次尝试成本 / 该次返回文件数，分摊额只是标签；"
        "禁止把格子总成本改成“只把通过那一首的分摊额加起来”。"
    )
    add_rule(
        "一格的总成本 = 该格全部尝试的生成费用（含失败）+ 该格全部播放文件的后处理费用。"
        "Suno 没有 gen_wall_time_sec，生成费用就是积分换算额；后处理费用算法与 ACE-Step 相同。"
    )
    add_rule(
        "单位候选成本 = 该格总成本 / 该格候选文件数（含未通过）。"
        "单位通过成本 = 该格总成本 / 该格综合合格文件数。"
        "通过数为0时，单位通过成本写“无通过样本”，禁止把分母改成1。"
        "两列都要报。只报其中一列的表不得作为台架结论。"
    )
    add_rule("turbo 等变体会在程序内改写 guidance_scale。成本与配置记录改写后的实际值，不记录被程序丢掉的输入值。")

    add_heading_cn("五、目标参数定义（仅T、D进入正式搜索）", 1)
    add_rule("T（速度）两档冻结为：T1=60 BPM；T2=80 BPM。")
    add_rule("D（力度包络）两档冻结为：D1=小起伏；D2=大起伏。D不是平均响度。")
    add_rule(
        "平均响度必须统一到同一积分 LUFS（ITU-R BS.1770）。"
        "对齐方法只允许一个整体增益。禁止压缩器、限制器、以及带峰值压限的响度归一化。"
        "增益前后各测一次 P90−P10；变化超过预试冻结的上限（起点0.2 dB）则这次响度处理作废，不得入库。"
    )
    add_rule("R（节奏规律）与 B（音色亮度）不作为操纵因子。它们和音区、打击乐比例、事件密度一起只作漂移监测，不决定综合合格。")
    add_rule("正式搜索条件为2×2：{T1,T2}×{D1,D2}，共4个条件格。")
    add_rule("同一速度下，ACE-Step 的 D1 与 D2 使用逐字相同的 caption。力度差别只来自后处理。")

    add_heading_cn("六、容差、漂移阈值与停表", 1)
    add_rule("先用预试音频设定各档容差和漂移阈值，再冻结。正式台架只执行冻结值，不得为凑满6首改阈值。")
    add_rule("预试音频来源允许：①已有标注条件的历史成品；②开跑前用 Suno 或 ACE-Step 生成的探针曲。二者用同一测量管线。")
    add_rule("预试按目标档分组，报告中位数、P25–P75、均值±标准差、组间是否重叠，以及请求值与实测值的偏差。")
    add_rule("T容差依据目标 BPM 与实测 BPM 的偏差设定。T1 与 T2 的正式区间不得重叠。半拍或倍拍样本先剔除，再估计容差。")
    add_rule(
        "D容差依据短时电平 P90−P10 设定。短时窗长与重叠率预试后冻结（起点：400毫秒窗、50%重叠）。"
        "D1 与 D2 的正式区间不得重叠。"
    )
    add_rule("历史标签与实测长期错位时，按实测重画档位，并在配置写明标签修正说明。禁止沿用已经对不上声音的文字标签。")
    add_rule(
        "预试结束后，若 T1/T2 或 D1/D2 仍然重叠、写不出互不重叠的区间："
        "停止正式台架。只允许修改包络深度、包络形状或生成控制后重新预试。"
        "禁止放宽容差、禁止合并两档。"
    )
    add_rule(
        "漂移阈值单独冻结，不进入综合合格。"
        "对每个后端、每个条件格，用预试样本计算下列量的 P10 与 P90："
        "活跃帧质心、音区（活跃帧音高中位数）、打击乐比例、每拍起音数、每秒起音数、节奏规律主指标。"
        "正式样本落在该格预试 P10–P90 之外，记 drift_flag=true。"
        "起点用 P10–P90；若预试样本少于8首，改用均值±2倍标准差，并在配置写明实际规则。"
    )
    add_rule("容差冻结后输出单页配置：各阈值、窗长、预试样本量、计算日期、测量脚本版本与哈希。正式台架引用该配置。")

    add_heading_cn("七、Prompt 与结构化输入", 1)
    add_rule("所有条件共用同一固定任务模板。只允许改本规定列出的槽位：bpm、keyscale、种子、动机句库中的一条、Suno 的力度意图词。")
    add_rule("模板写明：器乐、无人声、放松、低复杂度、无歌词。禁止互相冲突的速度词。")
    add_rule(
        "ACE-Step 必须显式传入 duration=60、bpm=60或80、timesignature=4、"
        "keyscale=冻结调性、lyrics 固定为 [Instrumental]、instrumental=true。"
        "caption 不超过512字符，且不得包含力度词、渐强渐弱词、和弦进行句、和声张力句。"
    )
    add_rule("调性写法只使用配置中的一种，例如 “A minor”。同一调性禁止混用 “A minor” 与 “Am”。")
    add_rule("ACE-Step 没有单独的和弦控制参数。caption 中不追加和弦进行，避免把未验证的句子当成已控制。")
    add_rule(
        "Suno 使用同一任务、同一 BPM 数字、同一配器约束。"
        "提示词必须写明本首的力度意图（小起伏或大起伏），以便追溯。"
        "保存全文、任务 ID 和模型版本。"
    )
    add_rule("禁止在文本中写“缓慢”同时又把目标设为80 BPM。")
    add_rule("同一后端、同一条件格内，曲与曲之间只允许更换种子和动机句库中的预设。不得改配器大类和情绪大类。")

    add_heading_cn("八、T如何控制", 1)
    add_rule("ACE-Step 的速度只由 bpm 参数控制：T1 写 60，T2 写 80。禁止只用自然语言速度词代替 bpm。")
    add_rule("Suno 在提示词中写明 60 或 80，以及与模板一致的放松器乐约束。")
    add_rule("速度是否合格，只看成品实测 BPM 是否落入该档冻结容差。参数写对但实测不达标，计为未命中。")
    add_rule("半拍、倍拍必须人工复核。疑似半拍或倍拍不得标为速度命中，也不得靠时间伸缩改成命中。")
    add_rule("速度不合格时，唯一动作是在预算内重生成。禁止用变速、拼接或力度包络掩盖速度失败。")

    add_heading_cn("九、D如何控制", 1)
    add_rule("ACE-Step 不使用模型原生力度曲线。每个 T 合格母版都做冻结的 D1 或 D2 音量包络，再做整体增益，再测量。")
    add_rule(
        "Suno 按顺序处理，不是两条并行路线。"
        "先用提示词生成并测后处理前的力度；速度已合格且力度已落入目标档时，不再叠加包络，只做整体增益。"
        "速度已合格但力度未落入目标档时，对该母版施加与 ACE-Step 相同的包络，再做整体增益，再测。"
        "速度未合格时不进入力度后处理。"
    )
    add_rule("每个 Suno 播放文件必须标明 d_path：prompt_only 或 envelope。两格的6首可以包含两种路径，但汇总表必须分列各自首数，禁止合成一个不带标签的命中率。")
    add_rule("归因用的同源力度对，一律从速度合格母版强制做 D1 与 D2，不用“提示词碰巧命中”代替这对。")
    add_rule("D1/D2 的曲线、深度、窗长预试后冻结。正式台架不得临时手调。")
    add_rule("禁止用整体增益代替力度包络。整体更响或更轻不算 D 操纵。")
    add_rule("日志必须同时有：请求的 T/D、d_path、后处理前的 P90−P10、最终播放文件的 P90−P10。缺任何一项不得入库。")

    add_heading_cn("十、其他变量、硬性不合格与漂移", 1)
    add_rule("配器使用冻结短名单，两后端同一表述。成品由人工勾选配器大类；听出短名单之外的主奏乐器，判硬性不合格。")
    add_rule("调性从冻结集合选取，同一配对组内请求调性一致。成品用冻结的调性估计器记录 key_estimate 与 key_match。调性估计不作为综合合格条件。")
    add_rule("拍号全台架为4/4。ACE-Step 写 timesignature=4。")
    add_rule(
        "无人声是硬性条件，不是漂移项。"
        "每首至少听开头、中段、结尾各5秒；听见主唱、哼唱或对白即不合格。"
        "抽查加严为全曲通听时，在配置中改规则并升版本。"
    )
    add_rule("禁止环境音叙事和骤变风格词进入提示词。")
    add_rule(
        "亮度监测：只在活跃帧上计算频谱质心，活跃门限预试后冻结。入库中位数、P25、P75。"
        "音区监测：活跃帧音高中位数（Hz）。音高跟踪器名称和参数预试后冻结。质心不得代替音区；跟踪失败时该字段写 missing，禁止填0。"
    )
    add_rule(
        "节奏监测分两层。拍间隔变异系数只记录速度稳不稳，不代表节奏规律。"
        "节奏规律主指标在下列二者中预试选定并冻结一个：起音相对最近拍位的时间偏差中位数（毫秒），或切分评分。"
        "另一项可以同时记录。每格至少抽查2首做人工复核，复核结论写入日志。"
    )
    add_rule("打击乐比例 = 冻结检测器标为打击瞬态的起音数 / 全部起音数。检测器名称与阈值预试后冻结。")
    add_rule("事件密度拆成两个数：每秒起音数，以及每拍起音数（拍长按实测 BPM 计算：60/实测BPM 秒）。")
    add_rule("drift_flag=true 的曲子可以留在工程通过集里，但不得进入第十二节的归因配对。漂移不推翻已经满足的 T、D 和响度合格。")

    add_heading_cn("十一、条件组合、尝试与样本量", 1)
    add_rule("工程预试：每个后端、每个条件格各有6个综合合格的播放文件。分后端计数，合计48个播放文件。这是工程数量，不是人体实验样本量。")
    add_rule(
        "独立母版：不同种子或不同动机句。同一母版只计1次生成。"
        "它的 D1 播放文件计入对应的 D1 格，D2 播放文件计入对应的 D2 格；"
        "禁止把这两个文件算进同一格，也禁止把它们算成两次生成。"
    )
    add_rule("同一原始音频的不同裁剪不算两个独立母版。")
    add_rule(
        "每格为凑满6个综合合格文件，可在冻结的尝试上限内重生成。"
        "上限的建议起点是每格18次尝试，以配置为准。"
        "一次 Suno 提交算1次尝试，不按返回的文件数重复计数。"
        "力度后处理不是新的尝试。"
    )
    add_rule("预算用尽仍不足6个综合合格文件：停止追加，照实报告通过率和两种成本。禁止放宽容差。")
    add_rule(
        "归因配对另计，不替代上面的6首。"
        "每个后端：同速不同力度的同源对至少6对，其中 T1 至少3对、T2 至少3对。"
        "近包络不同速对至少6对，其中 D1 至少3对、D2 至少3对。"
    )
    add_rule("近包络：两首播放文件的 P90−P10 之差的绝对值不超过冻结上限。上限的建议起点为2 dB，以预试配置为准。")
    add_rule("全部原始母版、未通过文件、通过文件分目录保存。禁止只留通过文件。")

    add_heading_cn("十二、配对曲例规则", 1)
    add_rule("力度归因只用同源变体：同一60秒母版、同一速度、同一 caption 或同一 Suno 任务母版，仅包络不同。")
    add_rule("速度归因：同一力度档、配器大类相同、动机句属于同一冻结族、仅 BPM 目标不同，并且满足近包络上限。同时报告第六节列出的漂移量。")
    add_rule("多种参数一起变化的曲子只进入工程观察表，不得单独写成“某一参数导致某效应”。")
    add_rule("配对曲同样必须是60.0±0.5秒。Suno 若做过乐句截取，两首使用同一套截取规则，并记录重复次数。")
    add_rule("速度配对必须同时报告每秒起音数和每拍起音数，避免把“速度更快所以每秒音符更多”写成织体变密。")

    add_heading_cn("十三、测量管线", 1)
    add_rule("目标命中的最终测量对象是播放文件：已完成该文件实际采用的力度处理，并已做整体增益。")
    add_rule("原始命中的测量对象是另一份文件：时长已合格，尚未做力度包络，尚未做 LUFS。两份都要保存。")
    add_rule(
        "测量前统一解码。目标采样率等于冻结检查点的实际输出采样率；"
        "ACE-Step 1.5 当前默认输出48000 Hz，若检查点不同，以该检查点实测为准并写入配置。"
        "Suno 重采样到同一采样率。双声道取均值变成单声道后再算电平、质心和响度。"
        "重采样算法写入脚本版本。测量用 WAV；平台返回的压缩文件只作原件，不作测量输入。"
    )
    add_rule(
        "每条记录至少包含：文件ID、后端、条件格、母版ID、d_path、"
        "成品时长、采样率、尝试序号、候选序号、"
        "gen_wall_time_sec（ACE-Step 母版）或 credits_spent（Suno 尝试）、post_wall_time_sec、"
        "后处理前 BPM、最终 BPM、半拍/倍拍人工标记、"
        "后处理前与最终的 P90、P10、P90−P10、峰值、包络斜率、"
        "增益前与增益后的积分 LUFS、施加的整体增益分贝、"
        "每秒起音数、每拍起音数、"
        "活跃帧质心的中位数与 P25/P75、音区中位数或 missing、"
        "拍间隔变异系数、节奏规律主指标、打击乐比例、"
        "key_estimate、key_match、配器人工结论、人声人工结论、"
        "drift_flag、drift_fields、fail_reason、脚本版本。"
    )
    add_rule("D 的主判定只用 P90−P10。峰值和包络斜率只记录。要更换主指标，必须预试书面改判并升版本。")
    add_rule("同一文件用同一脚本测两次，上述关键指标应一致。脚本版本和哈希写入每条记录。")

    add_heading_cn("十四、命中与验收判定", 1)
    add_rule("原始速度命中、原始力度命中：在第十三节的后处理前文件上判定。")
    add_rule("最终速度命中：最终播放文件的实测 BPM 落入该档冻结区间，且人工确认不是半拍或倍拍。")
    add_rule("最终力度命中：最终播放文件的 P90−P10 落入该档冻结区间，且与另一档的正式区间不重叠。")
    add_rule("响度合格：最终播放文件的积分 LUFS 落入冻结区间，且增益没有把 P90−P10 改变到超过第六节的上限。")
    add_rule("时长合格：60.0±0.5秒，且没有使用循环或拼接凑长度。")
    add_rule(
        "综合合格 = 时长合格 ∧ 最终速度命中 ∧ 最终力度命中 ∧ 响度合格 ∧ 无人声 ∧ 配器仍在短名单内。"
        "漂移不在这个合取里。drift_flag 单独成列。"
    )
    add_rule(
        "并列对比时，原始对原始，最终对最终。"
        "禁止用 ACE-Step 的原始力度命中去比 Suno 的最终力度命中；"
        "ACE-Step 的力度来自后处理，原始力度命中可以很低，这个数仍然要报。"
    )
    add_rule("命中升高同时尝试次数也升高时，通过率、单位候选成本、单位通过成本三列一起报。")
    add_rule(
        "fail_reason 只能取下列之一，禁止自由长句："
        "duration_out_of_range、bpm_out_of_band、half_or_double_time、"
        "d_out_of_band、lufs_out_of_band、vocal_or_speech、"
        "instrumentation_out_of_list、splice_or_loop、generation_error。"
        "漂移不写入 fail_reason。"
    )

    add_heading_cn("十五、条件输入模板", 1)
    add_plain("ACE-Step 正式调用冻结为下列结构。方括号是槽位。开跑前写入配置，不得临时改字段名或增删控制项。")
    add_plain("task_type = text2music")
    add_plain("batch_size = 1")
    add_plain("duration = 60")
    add_plain("bpm = 60 或 80")
    add_plain("timesignature = 4")
    add_plain("keyscale = [冻结调性，例如 A minor]")
    add_plain("lyrics = [Instrumental]")
    add_plain("instrumental = true")
    add_plain("thinking = false")
    add_plain("use_cot_metas = false")
    add_plain("use_cot_caption = false")
    add_plain("use_cot_language = false")
    add_plain("use_cot_lyrics = false")
    add_plain("inference_steps、guidance_scale、shift = 预试后冻结；记录程序实际生效值")
    add_plain("seed = 正整数；use_random_seed = false")
    add_plain("audio_format = wav")
    add_plain(
        "caption = This is a calm instrumental piece for quiet recovery. "
        "No vocals. Instrumentation: [冻结配器]. Motive: [动机句库中的一条]. "
        "The texture is simple and uncluttered."
    )
    add_plain("同一 bpm 与同一动机句下，D1 和 D2 的 caption 必须逐字相同。")
    add_plain("Suno 提示词与上述任务、BPM、配器、动机语义对齐，并另写本首力度意图；保存全文。")

    add_heading_cn("十六、目录、命名与日志", 1)
    add_rule("顶层目录：suno/ 与 ace_step/。其下均含 raw/、pre_d/、reject/、accept/、paired/、logs/、measures/。pre_d 存放后处理前的测量文件。")
    add_rule("播放文件命名：{backend}_T{1|2}_D{1|2}_{prompt|envelope}_seed{...}_id{...}.wav")
    add_rule(
        "每首一条 JSON。"
        "除第十三节的测量字段外，还要有：prompt 或 caption 全文、ace_step_params 或 suno_task、"
        "seed、attempt_index、candidate_index、master_id、pass、fail_reason、drift_flag、script_version。"
    )
    add_rule("从任一播放文件必须能追到：输入参数、后处理前文件、包络参数、增益、测量结果、是否综合合格、是否允许进入归因配对。")

    add_heading_cn("十七、交付物清单", 1)
    add_rule(
        "冻结配置一份：双后端版本与哈希、ACE-Step 变体、duration/bpm/key/拍号、"
        "CoT 开关、推理步数与实际 guidance、D 包络、LUFS 与增益规则、"
        "P90 窗长、T/D 容差、漂移阈值、配器与调性与动机库、"
        "尝试上限、Suno 计费三参数、AutoDL 单价、测量脚本哈希、"
        "音高跟踪器与打击乐检测器版本、乐句截取规则、近包络上限。"
    )
    add_rule("每后端4格各6个综合合格播放文件，以及全部失败候选和后处理前文件。")
    add_rule("每后端配对集：同源力度对至少6对（两个速度各至少3对）；近包络速度对至少6对（两个力度档各至少3对）。")
    add_rule("分后端表：原始命中、最终通过率、尝试次数、单位候选成本、单位通过成本。另附两后端并列对照。AutoDL 单价未填时，金额列留空，不得用猜测单价。")
    add_rule("单独的漂移表：质心、音区、打击乐比例、每拍起音数、每秒起音数、节奏规律主指标，按后端×条件格列出分布和超阈首数。")

    add_heading_cn("十八、禁止事项", 1)
    add_rule("禁止只跑单后端却写双后端对比结论。")
    add_rule("禁止用60秒播放时长代替 gen_wall_time_sec。")
    add_rule("禁止把同一母版的生成耗时计入 D1 和 D2 各一次。")
    add_rule("禁止用循环或拼接把短音频凑成60秒后计入通过。")
    add_rule("禁止放宽容差、放宽漂移阈值或改测量定义来凑满6首。")
    add_rule("禁止把漂移超阈写成目标未命中，或把目标未命中写进漂移表充数。")
    add_rule("禁止把平均响度差异当作力度档差异，禁止在 LUFS 步骤使用压缩或限制。")
    add_rule("禁止隐瞒后处理，把力度写成 ACE-Step 或 Suno 的原生可控结论。")
    add_rule("禁止混用两后端样本进入同一命中率或成本分母。")
    add_rule("禁止在正式台架中途更换权重、CoT 开关、测量脚本、输入结构或容差。")
    add_rule("禁止开启会改写 bpm、调性、时长或 caption 的自动补全。")

    add_heading_cn("十九、预试后必须冻结、正式前勾选", 1)
    add_rule("□ Suno 版本；一次提交的积分、返回文件数、积分兑美元")
    add_rule("□ ACE-Step 变体名、权重路径与哈希")
    add_rule("□ duration=60 已抽样验长；越界样本按失败重生成，没有拼接通过样本")
    add_rule("□ thinking 与全部 use_cot_* 为 false，抽查日志中的 bpm 与 caption 未被改写")
    add_rule("□ inference_steps、实际 guidance_scale、shift、batch_size=1、audio_format=wav")
    add_rule("□ gen_wall_time_sec 与 post_wall_time_sec 已自动采集，母版费用只计一次")
    add_rule("□ 预试曲清单、样本量、T/D 容差、分不开时的停表记录")
    add_rule("□ P90−P10 窗长与重叠率；D1/D2 包络；两档区间不重叠")
    add_rule("□ LUFS 目标、容差、整体增益规则、增益前后 P90−P10 允许变化")
    add_rule("□ 漂移阈值（含样本不足时改用的规则）与抽查比例")
    add_rule("□ 目标采样率、单声道折算、重采样算法")
    add_rule("□ 音高跟踪器、起音检测、打击乐检测器的名称与参数")
    add_rule("□ 节奏规律主指标选定结果，以及拍间隔变异只作速度稳定性")
    add_rule("□ 每格尝试上限；Suno 一次提交计1次尝试")
    add_rule("□ 配器短名单、调性写法、动机句库、乐句截取规则、近包络上限")
    add_rule("□ 人声与配器的人工勾选栏已做试听")
    add_rule("□ AutoDL 同配置每小时单价")
    add_rule("□ 测量脚本版本号与哈希；fail_reason 只用第十四节的词表")

    for path in OUTS:
        doc.save(path)
        print(path)


if __name__ == "__main__":
    main()
