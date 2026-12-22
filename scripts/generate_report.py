#!/usr/bin/env python3
"""将真实运行结果整理为 Markdown、HTML 及可选的 Word 报告。"""
from pathlib import Path
import csv
import html
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports'
OUT.mkdir(exist_ok=True)
SOURCE = (ROOT / 'src/main.cpp').read_text()
TITLES = [
    '数字图像读取及色彩、亮度、对比度变化',
    '数字图像变换与伽马校正',
    '数字图像的噪声去除',
    '图像的空间域锐化',
    '频率域低通和高通滤波',
    '数字图像复原',
    '人脸皮肤颜色分层',
]
CONTENTS = [
    '读取图像并改变色彩、亮度、对比度；完成直方图均衡化和规定化。',
    '选择不同的参数完成伽马校正，并比较亮度及细节变化。',
    '对图像加高斯噪声和椒盐噪声，利用中值滤波和统计排序滤波进行噪声去除。',
    '采用拉普拉斯算子对图像进行锐化，利用 Canny 算子进行边缘检测。',
    '对图像进行 FFT 变换，选择高斯低通滤波器和高斯高通滤波器完成频率域滤波。',
    '对图像进行高斯模糊和运动模糊退化，并采用维纳滤波进行图像复原。',
    '采用彩色图像分层方法，从彩色人脸图中提取皮肤区域并按色度进行分层着色。',
]
METHODS = [
    '输入为课程图集 4.2.07.tiff（512×512 彩色图），参考图为 lena512.BMP。OpenCV 按 BGR 读取，转为灰度后执行均衡化与规定化。亮度变换为 g=f+35；对比度变换为 g=1.4f−51；HSV 空间饱和度乘 1.5。所有输出均做 8 位饱和截断。彩色均衡化仅作用于 YCrCb 的 Y 通道。灰度均衡化使用累计分布；规定化将源图累计分布映射到参考图最接近的累计分布，源和参考无需同尺寸。',
    '采用幂律变换 s=255(r/255)^γ，γ 依次取 0.4、0.7、1.0、1.5、2.5。先生成 256 项查找表，再用 LUT 处理全部像素，所有实验保持同一灰度输入。这里指数直接为 γ，而不是 1/γ。',
    '以原灰度图作为无噪声参考，固定随机种子 2026，分别加入均值 0、标准差 20 的高斯噪声与总概率 0.05 的椒盐噪声（黑、白各 0.025）。高斯加噪在浮点域进行，再饱和量化到 8 位，因此边界处的实际噪声分布受到截断影响。中值滤波窗口为 5×5；统计排序滤波采用 alpha 截尾均值：对 25 个像素排序，去掉最低和最高各 4 个值，对中间 17 个值求均值。排序滤波使用反射边界，OpenCV 中值滤波采用复制边界。用 MSE 与 PSNR=10log10(255²/MSE) 比较结果。',
    '先以 3×3、σ=0.8 的高斯滤波抑制噪声。四邻域拉普拉斯核为 [0,1,0;1,−4,1;0,1,0]，以浮点保留有符号响应，再计算 g=f−0.8∇²f 并转为 8 位。Canny 同样使用平滑图，阈值为 60 和 120，Sobel 孔径为 3，启用 L2 梯度；其步骤包括梯度计算、非极大值抑制及双阈值连接。',
    '先作至少 32 像素反射填充，再扩展至 getOptimalDFTSize 返回的尺寸；本次为 576×576。cv::dft 计算二维离散傅里叶变换（在适合的尺寸上使用快速变换），保留实部和虚部。频率坐标采用 u=min(x,W−x)、v=min(y,H−y)，直流保持在数组左上角。高斯低通 H_L=exp[−(u²+v²)/(2D₀²)]，D₀=0.08min(H,W)=46.08 个频率格点；高通 H_H=1−H_L。两频谱通道均乘以滤波掩模，再以 DFT_SCALE 作逆变换并裁剪回原尺寸。频谱仅在显示时作 log(1+|F|)、归一化及中心平移。',
    '以同一灰度图为参考，构造两种典型退化模型：(1) 21×21、σ=4.0 的高斯模糊；(2) 21 像素长的水平匀速运动模糊。退化在浮点域进行，先反射填充 32 像素以缓解周期延拓带来的边界效应，再通过 PSF 到 OTF 的转换完成频域卷积，最后叠加均值 0、σ=2 的高斯噪声。维纳滤波器采用 Ĥ=conj(H)/(|H|²+K)，K=0.005 为经验噪声信号比。复原在反射填充域中进行，再裁剪回原图尺寸。PSNR 与 MSE 直接对原图和复原图的 8 位量化结果计算，模糊与加噪阶段也一并记录，便于对照复原改善幅度。',
    '实验使用经典彩色人脸测试图 4.2.04.tiff（512×512）。先以 5×5、σ=1.0 的高斯滤波抑制纹理噪声，再将 BGR 转换至 YCrCb 颜色空间。肤色判别采用 ITU-R BT.601 经验范围：Cr∈[133,173]、Cb∈[77,127]，对亮度 Y 不作约束以兼容不同光照。得到的二值掩模经过椭圆结构元 7×7 的形态学开运算去除孤立噪点，再闭运算填补小孔。最后按 Cr 值将皮肤像素划分为三层（Cr<140 偏冷、140≤Cr<155 中间、Cr≥155 偏暖），分别着以青蓝、橙、红三色（由冷到暖），并叠加在降低亮度的灰度背景上以便观察。',
]
ANALYSES = [
    '对比图依次给出原图、灰度图、增亮、增强对比度、增强饱和度、亮度通道均衡化、灰度均衡化、参考图及规定化结果。增加亮度会使部分高光截断，增强对比度扩大中间调差别但可能损失极暗或极亮细节；饱和度增强主要改变颜色鲜艳程度。直方图均衡化重新分配灰度，不能理解为让离散直方图每个柱子完全相等。规定化使灰度分布趋近参考，受有限灰度级和一对多映射限制，不保证精确一致。彩色均衡化保留色度通道，但转换与截断仍可能带来颜色差异。',
    'γ<1 时中间灰度上升，暗处细节更容易观察；γ>1 时中间灰度下降，图像变暗。γ=1 保持输入不变，已经通过逐像素恒等验证。γ=0.4 提亮最强，γ=2.5 压暗最强；过强变换会压缩部分灰度层次，因此参数应根据观察目标选择。',
    '下表由本次运行的 metrics.csv 直接读取。两种滤波都改善了该图像的 PSNR，本组参数下中值滤波在两类噪声上均优于截尾均值，椒盐噪声上的优势尤其明显。原因是脉冲点偏离邻域主体，中值较少受其影响；截尾均值仍可能保留较多脉冲，且均值会平滑边缘。高斯噪声的滤波也会牺牲纹理。该结论只对应本图像、噪声强度和窗口，不能推断对所有图像均成立。',
    '锐化图中辣椒轮廓及细纹的局部对比度增强，Canny 图保留较细的结构边缘。拉普拉斯是二阶微分，对噪声也敏感，因此先平滑；更大的锐化系数容易带来过冲和截断。Canny 输出是二值边缘图，不是增强后的原图。拉普拉斯展示图加 128 以区分正负响应，真实浮点响应另存于 laplacian.yml.gz。',
    '低通结果变平滑，细小纹理及边缘变弱；高通结果抑制缓慢变化的亮度，突出轮廓与局部细节。高斯掩模平滑过渡，较理想截止滤波器不易产生明显振铃。高通含负值，显示时只加 128 再截断，不能用该 PNG 参与重建；真实浮点结果保存在 frequency.yml.gz。数值检查使用未量化浮点图，验证 FFT 往返重建及低通+高通重建。反射填充减轻周期延拓产生的边界不连续，但不等于消除所有边界影响。',
    '从表 6-1 可见，高斯退化下模糊图的 PSNR 约为 15.74 dB，叠加 σ=2 噪声后几乎不变，而维纳滤波可将其提升至约 24.97 dB；运动模糊下 PSNR 由 15.84 dB 提升到 23.00 dB。说明维纳滤波在已知 PSF 且噪声水平合理的条件下能够显著恢复图像清晰度。高斯模糊具有低通性质，复原相对容易；运动模糊的 OTF 在某些频率处接近零，对应频率分量的反演受 K 抑制，因此复原 PSNR 略低于高斯情形。反射填充减轻了边界振铃，K 取值过小会放大噪声，过大则复原不足，需在二者之间折中。',
    '从对比图可见，基于 YCrCb 经验阈值的掩模能够有效提取人脸和肩膀等主要皮肤区域，对帽子、头发和背景的误识别较少。按 Cr 进行三层着色后，暖色调（Cr≥155）主要分布在额头、脸颊和肩部等偏红润区域，中间色调（140≤Cr<155）处于过渡区域，偏冷色调（Cr<140）较少出现，符合健康肤色在 Cr 通道的分布特征。形态学开闭运算显著消除了孤立噪点和小孔。该方法仅依赖色度阈值，无需训练，但在极端光照或低饱和度图像上可能失效，可结合 HSV 空间饱和度约束或自适应阈值进一步改进。',
]
FUNCTIONS = [
    ['histogram','matchHistogram','lab1'],
    ['gammaCorrect','lab2'],
    ['trimmedMean','gaussianNoise','saltPepper','lab3'],
    ['lab4'],
    ['spectrum','gaussianMask','inverseFiltered','lab5'],
    ['psfToOtf','applyPsf','wienerRestore','lab6'],
    ['skinMaskYCrCb','lab7'],
]

def function_source(name):
    match = re.search(r'^(?:Mat|void|std::array<double,256>) '+name+r'\(', SOURCE, re.M)
    if not match:
        raise RuntimeError(name)
    start = match.start()
    brace = SOURCE.index('{', start)
    depth = 1
    end = brace + 1
    while depth:
        depth += (SOURCE[end] == '{') - (SOURCE[end] == '}')
        end += 1
    return SOURCE[start:end]

# 统一内容块用于生成不同格式，避免各版本数据不一致。
blocks = [('title', '数字图像处理实验报告书（实验一至七）'),
          ('p', '学院：计算机科学与工程学院    专业：________'),
          ('p', '学生姓名：________    学生学号：________'),
          ('p', '任课教师：沃焱    成绩：________'),
          ('p', '本报告依照附件实验报告的栏目重建，含实验内容、过程代码及结果图；覆盖实验一至七，个人信息与成绩留空。'),
          ('p', '实验环境：C++17、GCC 15.2.0、OpenCV 4.10.0、CMake；CPU 运行，无需图形桌面。结果来自实际执行，实验一至六默认数据为课程图集 4.2.07.tiff（参考图 lena512.BMP），实验七使用彩色人脸图 4.2.04.tiff。')]
for i in range(7):
    n = i+1
    blocks += [('page',''),('h1',f'实验{n}  {TITLES[i]}'),('h2','1. 实验内容'),('p',CONTENTS[i]),
               ('h2','2. 实验过程及结果'),('p',METHODS[i]),
               ('p',f'运行命令：./build/image_labs --lab {n}；结果目录：results/lab{n}/。完整程序见 src/main.cpp，以下摘录核心实现，公共读写、图像显示和参数解析见源文件。')]
    for name in FUNCTIONS[i]:
        blocks.append(('code',function_source(name)))
    blocks += [('image',f'../results/lab{n}/comparison.png'),('caption',f'图{n}-1  实验{n}处理结果对比（各子图按从左到右、从上到下排列）')]
    if n == 1:
        blocks += [('image','../results/lab1/histograms/comparison.png'),('caption','图1-2  原图、均衡化、规定化和参考图的灰度直方图（横轴0～255，各图纵轴分别归一化）')]
    if n in (3,5,6,7):
        with (ROOT/f'results/lab{n}/metrics.csv').open() as f:
            rows = list(csv.reader(f))
        caption = {3:'去噪客观指标',5:'频域参数与数值验证',6:'维纳滤波复原 PSNR 与 MSE',7:'人脸皮肤分层像素统计'}[n]
        blocks += [('caption',f'表{n}-1  '+caption),
                   ('table',rows)]
    blocks += [('h2','3. 结果分析与体会'),('p',ANALYSES[i])]
blocks += [('page',''),('h1','验证与复现说明'),
           ('p','执行 cmake -S . -B build、cmake --build build -j2、ctest --test-dir build --output-on-failure 后，运行 ./build/image_labs（--lab 0..7）。CTest 检查 γ=1 恒等映射、同分布规定化、排序滤波常量与脉冲、奇偶尺寸频域互补重建、高通直流抑制、低通常量保持、维纳滤波 PSNR 提升以及肤色掩模对肤色与蓝色背景的判别能力。固定随机种子支持同一环境下的复现。'),
           ('p','主要调试要点：高斯加噪必须先转浮点；拉普拉斯与高通在量化前必须保留负值；FFT 逆变换必须缩放；显示频谱的中心平移不应误用到未平移的滤波数组；PSF 转换为 OTF 时必须将核中心循环移至 (0,0) 以消除位移；肤色阈值应作用于 YCrCb 空间而非 BGR，并配合形态学去噪。'),
           ('p','报告中的结果只反映默认图像及参数；报告脚本当前按默认输入编写，切换输入后应同步更新图像说明、参数及分析。学生需据实际情况填写个人信息并核对打印分页。'),
           ('h1','参考资料'),
           ('p','[1] 课程附件：《实验及课程考核安排W-2026.pdf》，实验内容及要求。'),
           ('p','[2] 课程附件：《图像处理课程实验报告-2026.doc》，实验栏目与格式说明。'),
           ('p','[3] Gonzalez R C, Woods R E. Digital Image Processing（4th Edition）[M]. New York: Pearson, 2018. 第5章（图像复原）、第6章（彩色图像处理）。')]
md=[]
ht=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>实验一至七报告</title>',
    '<style>body{max-width:960px;margin:40px auto;font:16px/1.7 "SimSun",serif}p{text-indent:2em;text-align:justify;margin:0}h1,h2{font-family:serif}pre{white-space:pre-wrap;font:12px/1.4 monospace;background:#f5f5f5;padding:12px}img{width:100%}.caption{text-align:center;text-indent:0}table{border-collapse:collapse;width:100%}td,th{border:1px solid #888;padding:5px}.page{break-before:page}@media print{body{margin:0}pre{font-size:9px}}</style><body>']
for kind,value in blocks:
    if kind in ('title','h1','h2'):
        level=2 if kind=='h2' else 1
        md.append('#'*level+' '+value)
        ht.append(f'<h{level}>{html.escape(value)}</h{level}>')
    elif kind in ('p','caption'):
        md.append(value)
        ht.append(f'<p class="{kind}">{html.escape(value)}</p>')
    elif kind=='code':
        md.append('```cpp\n'+value+'\n```'); ht.append('<pre>'+html.escape(value)+'</pre>')
    elif kind=='image':
        md.append(f'![实验结果]({value})'); ht.append(f'<img alt="实验结果" src="{value}">')
    elif kind=='table':
        md.append('\n'.join(['| '+' | '.join(value[0])+' |','| '+' | '.join(['---']*len(value[0]))+' |']+['| '+' | '.join(row)+' |' for row in value[1:]]))
        ht.append('<table>'+''.join('<tr>'+''.join('<td>'+html.escape(cell)+'</td>' for cell in row)+'</tr>' for row in value)+'</table>')
    elif kind=='page':
        ht.append('<div class="page"></div>')
(OUT/'实验一至七报告.md').write_text('\n\n'.join(md)+'\n')
(OUT/'实验一至七报告.html').write_text('\n'.join(ht)+'</body></html>')
try:
    from docx import Document
    from docx.shared import Inches, Pt, Cm
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
except ImportError:
    print('已生成 Markdown/HTML；安装 python-docx 后重新运行可生成 Word。')
else:
    doc=Document()
    section=doc.sections[0]
    section.page_width=Cm(21); section.page_height=Cm(29.7)
    section.left_margin=section.right_margin=Cm(2.5)
    normal=doc.styles['Normal']
    normal.font.name='SimSun'; normal.font.size=Pt(10.5)
    normal.element.rPr.rFonts.set(qn('w:eastAsia'),'宋体')
    normal.paragraph_format.first_line_indent=Pt(21)
    normal.paragraph_format.line_spacing=Pt(20)
    normal.paragraph_format.space_before=normal.paragraph_format.space_after=Pt(0)
    for kind,value in blocks:
        if kind=='page': doc.add_page_break()
        elif kind=='title': doc.add_heading(value,0)
        elif kind in ('h1','h2'): doc.add_heading(value,1 if kind=='h1' else 2)
        elif kind=='p':
            p=doc.add_paragraph(value); p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
        elif kind=='code':
            p=doc.add_paragraph(); p.paragraph_format.first_line_indent=Pt(0)
            p.paragraph_format.line_spacing=Pt(10)
            run=p.add_run(value); run.font.name='Consolas';run.font.size=Pt(7)
        elif kind=='caption':
            p=doc.add_paragraph(value);p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.first_line_indent=Pt(0)
        elif kind=='image':
            p=doc.add_paragraph();p.paragraph_format.first_line_indent=Pt(0);p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str((OUT/value).resolve()),width=Inches(6.2))
        elif kind=='table':
            table=doc.add_table(rows=0,cols=len(value[0]));table.style='Table Grid'
            for row in value:
                cells=table.add_row().cells
                for cell,text in zip(cells,row):cell.text=text
    doc.save(OUT/'实验一至七报告.docx')
    print('已生成 Word、Markdown、HTML 报告。')
