# 数字图像处理：实验一至七

依据 `attachments/实验及课程考核安排W-2026.pdf` 与实验报告模板实现，使用 C++17 / OpenCV 4。所有代码注释为中文；无需容器或图形桌面。

## 构建与运行

需要 `libopencv-dev`（OpenCV 4.x）与 CMake ≥ 3.16：

```bash
sudo apt install -y libopencv-dev cmake build-essential
python3 scripts/extract_images.py   # 解压课程图集到 data/
cmake -S . -B build -DCMAKE_EXPORT_COMPILE_COMMANDS=ON   # 同时生成 compile_commands.json 供 clangd 使用
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/image_labs
```

编辑器补全使用 clangd：`compile_commands.json` 生成于 `build/`，仓库根目录的 `.clangd` 已指向该目录。

在项目根目录运行。默认使用课程图集 `data/4.2.07.tiff`，规定化参考图为 `data/lena512.BMP`，实验七人脸图为 `data/4.2.04.tiff`。默认依次运行实验一至七。

```bash
./build/image_labs --lab 1
./build/image_labs --lab 2 --input data/boat.BMP --output results_boat
./build/image_labs --lab 1 --input data/4.2.07.tiff --reference data/girl.tiff
./build/image_labs --help
```

`--lab 0` 为全部实验，1～7 为单个实验；`--input` 和 `--reference` 接受 OpenCV 能解码的图像路径。按 8 位 BGR 或灰度读取，16 位输入会由解码器转换为 8 位，本项目不做医学高位深保真处理。输入无法读取或参数不合法时返回非零状态码。修改输入时建议指定新输出目录；重复运行同一目录会覆盖同名文件。

## 实验与输出

| 实验 | 内容 | 输出目录 |
| --- | --- | --- |
| 一 | 读取、灰度、亮度、对比度、饱和度、灰度与彩色亮度均衡化、参考直方图规定化 | results/lab1 |
| 二 | γ=0.4、0.7、1.0、1.5、2.5 的伽马变换 | results/lab2 |
| 三 | 高斯/椒盐加噪，5×5 中值和 alpha 截尾均值排序滤波 | results/lab3 |
| 四 | 四邻域拉普拉斯锐化、Canny 边缘检测 | results/lab4 |
| 五 | FFT 频谱、高斯低通、高斯高通、掩模与逆变换 | results/lab5 |
| 六 | 高斯模糊 + 水平运动模糊退化，频域维纳滤波复原 | results/lab6 |
| 七 | YCrCb 肤色阈值 + 形态学，按 Cr 值三层着色 | results/lab7 |

每个目录的 `comparison.png` 为带标签的对比图，另有各处理步骤的独立 PNG。实验一直方图在 `lab1/histograms/comparison.png`。实验三的 `metrics.csv` 为实际 MSE/PSNR，固定种子 2026。实验五的 `metrics.csv` 包含截止频率、FFT 尺寸及浮点重建误差。实验六的 `metrics.csv` 记录模糊、加噪、维纳复原三个阶段的 PSNR/MSE。实验七的 `metrics.csv` 给出皮肤像素总数、占比与三层分布。

高通和拉普拉斯包含负值，PNG 显示时加 128 后截断。原始有符号浮点数据保存在 `lab4/laplacian.yml.gz`、`lab5/frequency.yml.gz` 与 `lab6/restoration.yml.gz`（这些 `*.yml.gz` 不入库），可用 `cv::FileStorage` 读取。禁止用显示 PNG 代替浮点数据进行互补重建。低通和高通掩模互补，重建误差应小于 0.01 灰度级。`results/run.txt` 记录输入、版本、尺寸和种子。

## 实验报告

- `reports/实验一至七报告.docx`：按附件栏目重建的 Word 报告，包含核心代码、结果图、测量数据及分析。
- `reports/实验一至七报告.html`：浏览器打开或打印，需保留相邻 `results/` 目录。
- `reports/实验一至七报告.md`：便于查看和修改的文本版本。
- `reports/实验一至五报告.*`：早期版本，仅作历史存档。

个人姓名、学号、专业和成绩未代填。未包含另行选题的课程设计。

重新生成报告（Word 需要 python-docx；仅生成 Markdown/HTML 则只需标准库）：

```bash
python3 -m venv /tmp/graphic-report-venv
/tmp/graphic-report-venv/bin/pip install -r scripts/requirements-report.txt
/tmp/graphic-report-venv/bin/python scripts/generate_report.py
```

报告按默认图像与参数撰写。更换输入后，除重新生成图片和数值，还须同步修改报告脚本中的输入说明及分析。

## 协作说明

- 仓库采用单分支主干开发，建议在功能分支上提交后发起 Pull Request。
- `data/` 与 `attachments/` 不入库：前者由 `scripts/extract_images.py` 从课程图集生成，后者为课程私有材料。组员首次克隆后需自行放置 `attachments/实验图集.zip` 并执行解压脚本。
- `results/` 中除 `*.yml.gz` 外的 PNG 与 CSV 入库，作为报告证据；浮点原始数据由程序运行时重新生成。
- 提交前请确保 `ctest --test-dir build --output-on-failure` 通过。

## 算法检查

CTest 覆盖伽马恒等映射、直方图规定化恒等映射、排序滤波常量保持与脉冲去除、奇偶尺寸频域互补重建、低通常量保持、高通直流抑制、维纳滤波 PSNR 提升，以及肤色掩模对肤色与蓝色背景的判别。运行全部实验时，实验五还会对实际图像执行频域重建检查。程序使用真实结果计算指标，不将视觉增强误称为质量指标提升。
