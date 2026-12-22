// ============================================================================
// 数字图像处理课程实验（实验一至七）—— 主程序
//
// 运行方式：
//   ./build/image_labs                   依次运行实验一至七，输出到 results/
//   ./build/image_labs --lab 6           只运行实验六（0 表示全部，1..7 表示单个）
//   ./build/image_labs --self-test       运行算法自检（CTest 也调用此项）
//   ./build/image_labs --input 图 --reference 参考图 --output 目录
//
// 文件组织：
//   1. 公共辅助函数：数据转换、保存、对比图拼接、直方图
//   2. 实验一 ～ 实验七 的处理函数 lab1() ～ lab7()
//   3. selfTest()：可自动验证的算法不变量检查
//   4. main()：命令行解析与调度
//
// 通用数值约定：
//   输入输出图像均为 8 位（CV_8U）；滤波、微分、频域运算前先转为浮点 CV_32F，
//   保留中间精度和负值，最后再饱和量化回 8 位。
//   含负值的图（拉普拉斯、高通）在显示时统一加 128 偏移，但显示 PNG 只是 8 位
//   截断可视化，不参与任何数值运算；真正的浮点结果另存为 *.yml.gz。
// ============================================================================

#include <opencv2/opencv.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs = std::filesystem;
using cv::Mat;

// 断言式检查：条件不满足时抛出异常，由 main 的 try/catch 统一打印错误并以非零码退出。
void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

// 彩色（BGR）转灰度；输入本身已是单通道时克隆返回，避免与原图共享内存。
// OpenCV 使用 ITU-R BT.601 加权：Y = 0.299R + 0.587G + 0.114B。
Mat gray(const Mat& input) {
    Mat result;
    if (input.channels() == 1) result = input.clone();
    else cv::cvtColor(input, result, cv::COLOR_BGR2GRAY);
    return result;
}

// 转为 8 位无符号图：convertTo 自带四舍五入与饱和截断（<0 取 0，>255 取 255）。
Mat as8(const Mat& input) {
    Mat out; input.convertTo(out, CV_8U); return out;
}

// 线性拉伸到 0～255 并转 8 位。仅用于把浮点数据（如 PSF、频谱幅度）显示成 PNG，
// 不可再用于数值计算（会丢失量纲和负值信息）。
Mat displayRange(const Mat& input) {
    Mat out; cv::normalize(input, out, 0, 255, cv::NORM_MINMAX, CV_8U); return out;
}

// 保存 PNG；imwrite 返回 false（路径不可写等）时抛异常。
void save(const fs::path& dir, const std::string& name, const Mat& image) {
    require(cv::imwrite((dir / (name + ".png")).string(), image), "图像保存失败：" + name);
}

// 把若干 “标签+图像” 拼成 3 列网格对比图 comparison.png。
// 单通道图先转 BGR 以便统一画布；每格按比例缩放到 310×240 内并居中；
// 顶部留 30 像素用 putText 画英文标签（OpenCV 内置字体不支持中文）。
void montage(const fs::path& dir, const std::vector<std::pair<std::string, Mat>>& items) {
    const int cols = 3, width = 320, height = 280;
    Mat canvas(((int(items.size()) + cols - 1) / cols) * height, cols * width, CV_8UC3, cv::Scalar(245,245,245));
    for (size_t i=0; i<items.size(); ++i) {
        Mat color, scaled;
        if (items[i].second.channels()==1) cv::cvtColor(items[i].second,color,cv::COLOR_GRAY2BGR);
        else color=items[i].second;
        double scale=std::min(310.0/color.cols, 240.0/color.rows);
        cv::resize(color,scaled,cv::Size(),scale,scale,cv::INTER_AREA);
        int x=int(i)%cols*width, y=int(i)/cols*height;
        scaled.copyTo(canvas(cv::Rect(x+(width-scaled.cols)/2,y+30,scaled.cols,scaled.rows)));
        cv::putText(canvas,items[i].first,cv::Point(x+8,y+21),cv::FONT_HERSHEY_SIMPLEX,0.48,cv::Scalar(20,20,20),1,cv::LINE_AA);
    }
    save(dir,"comparison",canvas);
}

// 归一化灰度直方图：h[v] = 灰度级 v 出现的频率（概率），各元素之和为 1。
// 归一化后不同尺寸的图像也可以直接比较分布形状。
std::array<double,256> histogram(const Mat& image) {
    std::array<double,256> h{};
    for(int y=0;y<image.rows;++y) for(int x=0;x<image.cols;++x) ++h[image.at<uchar>(y,x)];
    for(auto& v:h) v/=double(image.total());
    return h;
}

// 把直方图画成 220×512 柱状图（每个灰度级占 2 像素宽），
// 纵轴按峰值归一化到 200 像素高，便于比较处理前后的分布变化。
Mat histPlot(const Mat& image) {
    auto h=histogram(image); double peak=*std::max_element(h.begin(),h.end());
    Mat plot(220,512,CV_8U,cv::Scalar(255));
    for(int i=0;i<256;++i) cv::line(plot,{2*i,219},{2*i,219-cvRound(h[i]/peak*200)},cv::Scalar(0),2);
    return plot;
}

// 直方图规定化（直方图匹配）。
// 原理：分别求源图与参考图的累计分布函数（CDF）s[]、r[]；
// 对源图每个灰度级 i，在 r[] 中找与 s[i] 最接近的灰度级 k，令 i→k；
// 用这 256 项映射表（LUT）一次性变换源图，使源图 CDF 尽量逼近参考图 CDF。
// 由于灰度级离散，只能近似匹配；映射单调不减。参考图只用到直方图，
// 因此不要求与源图同尺寸。
Mat matchHistogram(const Mat& source, const Mat& reference) {
    auto s=histogram(source), r=histogram(reference);
    for(int i=1;i<256;++i) {s[i]+=s[i-1]; r[i]+=r[i-1];}   // 原地累加得到 CDF
    Mat lut(1,256,CV_8U);
    int j=0;                                                 // 双指针：j 只增不减，整体 O(256)
    for(int i=0;i<256;++i) {
        while(j<255 && r[j]<s[i]) ++j;                       // 找到首个 r[j] >= s[i]
        int k=j;
        if(j>0 && std::abs(r[j-1]-s[i])<std::abs(r[j]-s[i])) k=j-1; // 与前一项比较，取更接近者
        lut.at<uchar>(i)=uchar(k);
    }
    Mat out; cv::LUT(source,lut,out); return out;
}

// 伽马（幂律）变换：s = 255*(r/255)^gamma，先用 256 项查找表离散化再整体映射。
// gamma<1 拉伸暗部（图像变亮），gamma>1 压缩暗部（图像变暗），gamma=1 为恒等。
// 指数直接取 gamma，而不是 1/gamma。
Mat gammaCorrect(const Mat& source, double gamma) {
    require(std::isfinite(gamma)&&gamma>0,"伽马必须是正有限数");
    Mat lut(1,256,CV_8U), out;
    for(int i=0;i<256;++i) lut.at<uchar>(i)=cv::saturate_cast<uchar>(255*std::pow(i/255.0,gamma));
    cv::LUT(source,lut,out); return out;
}

// 5×5 alpha 截尾均值（统计排序）滤波，用于去噪：
// 1) 反射边界填充 2 像素（BORDER_REFLECT_101：……cba|abcdef……），避免窗口越界；
// 2) 每个像素取 5×5=25 个邻域值并升序排序；
// 3) 去掉最低 4 个和最高 4 个（alpha=4），对中间 17 个（下标 4..20）求平均。
// 排序后抛弃极端值，因此对椒盐脉冲稳健，同时比中值滤波保留更多灰度层次。
Mat trimmedMean(const Mat& source) {
    Mat padded,out(source.size(),CV_8U);
    cv::copyMakeBorder(source,padded,2,2,2,2,cv::BORDER_REFLECT_101);
    for(int y=0;y<source.rows;++y) for(int x=0;x<source.cols;++x) {
        std::array<uchar,25> values{}; int i=0;
        for(int dy=0;dy<5;++dy) for(int dx=0;dx<5;++dx) values[i++]=padded.at<uchar>(y+dy,x+dx);
        std::sort(values.begin(),values.end()); int sum=0;
        for(int k=4;k<21;++k) sum+=values[k];
        out.at<uchar>(y,x)=cv::saturate_cast<uchar>(sum/17.0);
    }
    return out;
}

// 高斯加噪：在浮点域叠加 N(0, 20²) 噪声后再饱和量化回 8 位。
// 若直接在 uchar 上相加会溢出回绕，所以必须先转 CV_32F。
Mat gaussianNoise(const Mat& source, cv::RNG& rng) {
    Mat f,noise(source.size(),CV_32F); source.convertTo(f,CV_32F);
    rng.fill(noise,cv::RNG::NORMAL,0,20); return as8(f+noise);
}

// 椒盐噪声：逐像素取 u~U(0,1)，
// u<0.025 置 0（黑点/椒），0.025<=u<0.05 置 255（白点/盐），
// 总噪声概率 0.05，黑白各占 0.025。
Mat saltPepper(const Mat& source, cv::RNG& rng) {
    Mat out=source.clone();
    for(int y=0;y<out.rows;++y) for(int x=0;x<out.cols;++x) {
        double u=rng.uniform(0.0,1.0);
        if(u<0.025) out.at<uchar>(y,x)=0;
        else if(u<0.05) out.at<uchar>(y,x)=255;
    }
    return out;
}

// 二维 DFT 正变换：输出复数频谱 CV_32FC2，直流分量位于左上角 (0,0)，未中心平移。
// 频率坐标约定见 gaussianMask()。
Mat spectrum(const Mat& source) {
    Mat f,F; source.convertTo(f,CV_32F); cv::dft(f,F,cv::DFT_COMPLEX_OUTPUT); return F;
}

// 频域高斯低通掩模：H(u,v) = exp(-(u²+v²)/(2*cutoff²))。
// 关键点——频率距离使用“环绕坐标”：
//   u = min(x, W-x), v = min(y, H-y)
// 因为 DFT 未做中心平移，x>W/2 的部分对应负频率；该写法使掩模与未平移频谱的
// 排列严格一致，且奇数尺寸同样成立。cutoff 即截止频率 D0，单位为频域格点（bin）。
Mat gaussianMask(cv::Size size,double cutoff) {
    Mat mask(size,CV_32F);
    for(int y=0;y<size.height;++y) for(int x=0;x<size.width;++x) {
        double u=std::min(x,size.width-x), v=std::min(y,size.height-y);
        mask.at<float>(y,x)=float(std::exp(-(u*u+v*v)/(2*cutoff*cutoff)));
    }
    return mask;
}

// 频域滤波的反变换：把复数频谱的实部、虚部各自乘以同一实数掩模（线性性），
// 合并后做逆 DFT。DFT_SCALE 让 idft 带 1/(MN) 归一化系数，输出才是原灰度尺度。
// 返回浮点图（不量化），供数值误差检查与显示。
Mat inverseFiltered(const Mat& F,const Mat& mask) {
    std::vector<Mat> planes; cv::split(F,planes);
    planes[0]=planes[0].mul(mask); planes[1]=planes[1].mul(mask);
    Mat filtered,out; cv::merge(planes,filtered);
    cv::idft(filtered,out,cv::DFT_REAL_OUTPUT|cv::DFT_SCALE); return out;
}

// 频谱显示用的中心平移：把 (0,0) 的直流搬到 (W/2, H/2)，相当于四象限循环互换。
// 用取模实现，奇数尺寸也正确。只影响显示，不参与滤波计算。
Mat centered(const Mat& source) {
    Mat out(source.size(),source.type());
    for(int y=0;y<source.rows;++y) for(int x=0;x<source.cols;++x)
        out.at<uchar>((y+source.rows/2)%source.rows,(x+source.cols/2)%source.cols)=source.at<uchar>(y,x);
    return out;
}

// 频谱可视化：|F| -> log(1+|F|) 压缩动态范围 -> 归一化到 0..255 -> 中心平移。
Mat spectrumDisplay(const Mat& F) {
    std::vector<Mat> planes; cv::split(F,planes); Mat magnitude;
    cv::magnitude(planes[0],planes[1],magnitude); magnitude+=1; cv::log(magnitude,magnitude);
    return centered(displayRange(magnitude));
}

// 实验一：图像读取、色彩/亮度/对比度变换、直方图均衡化与规定化。
// 输出：original、gray、brightness +35（g=f+35）、contrast 1.4（g=1.4f-51）、
//       saturation x1.5（HSV 的 S 通道放大）、equalized Y（YCrCb 的 Y 通道均衡化，
//       色度不变）、equalized（灰度均衡化）、reference（参考图）、matched（规定化），
//       以及直方图对比图 histograms/comparison.png。
void lab1(const Mat& color,const Mat& reference,const fs::path& dir) {
    Mat g=gray(color), equalized,matched=matchHistogram(g,reference),bright,contrast,hsv,saturated,ycc;
    cv::equalizeHist(g,equalized);
    color.convertTo(bright,CV_8U,1,35);        // alpha=1, beta=35：加亮度，自动饱和截断
    color.convertTo(contrast,CV_8U,1.4,-51);   // alpha=1.4, beta=-51：拉大对比度
    cv::cvtColor(color,hsv,cv::COLOR_BGR2HSV); std::vector<Mat> c; cv::split(hsv,c);
    c[1].convertTo(c[1],CV_8U,1.5); cv::merge(c,hsv); cv::cvtColor(hsv,saturated,cv::COLOR_HSV2BGR);
    cv::cvtColor(color,ycc,cv::COLOR_BGR2YCrCb); cv::split(ycc,c); cv::equalizeHist(c[0],c[0]);
    cv::merge(c,ycc); Mat colorEq; cv::cvtColor(ycc,colorEq,cv::COLOR_YCrCb2BGR);
    std::vector<std::pair<std::string,Mat>> images={{"original",color},{"gray",g},{"brightness +35",bright},{"contrast 1.4",contrast},{"saturation x1.5",saturated},{"equalized Y",colorEq},{"equalized",equalized},{"reference",reference},{"matched",matched}};
    for(const auto& item:images) save(dir,item.first,item.second);
    montage(dir,images);
    montage(dir / "histograms",{{"source histogram",histPlot(g)},{"equalized histogram",histPlot(equalized)},{"matched histogram",histPlot(matched)},{"reference histogram",histPlot(reference)}});
}

// 实验二：伽马校正。对同一灰度图依次取 gamma = 0.4、0.7、1.0、1.5、2.5，
// 文件名形如 gamma_0.4（to_string 只取前 3 个字符）。gamma=1.0 为恒等对照。
void lab2(const Mat& g,const fs::path& dir) {
    std::vector<std::pair<std::string,Mat>> images={{"original",g}};
    for(double gamma:{0.4,0.7,1.0,1.5,2.5}) {
        std::string name="gamma_"+std::to_string(gamma).substr(0,3);
        Mat result=gammaCorrect(g,gamma); save(dir,name,result); images.push_back({name,result});
    }
    montage(dir,images);
}

// 实验三：噪声去除。以原灰度图为无噪声参考，固定随机种子 2026，
// 分别对高斯噪声图和椒盐噪声图做 5×5 中值滤波（cv::medianBlur）与
// 5×5 alpha 截尾均值滤波（trimmedMean），保存 noisy/median/trimmed 三阶段图，
// 并把 MSE 与 PSNR 写入 metrics.csv（PSNR = 10*log10(255²/MSE)）。
void lab3(const Mat& g,const fs::path& dir) {
    cv::RNG rng(2026); Mat gn=gaussianNoise(g,rng),sp=saltPepper(g,rng);
    std::ofstream metrics(dir/"metrics.csv"); metrics<<"noise,method,psnr_db,mse\n";
    std::vector<std::pair<std::string,Mat>> images;
    for(const auto& item:std::vector<std::pair<std::string,Mat>>{{"gaussian",gn},{"salt_pepper",sp}}) {
        Mat median; cv::medianBlur(item.second,median,5); Mat trim=trimmedMean(item.second);
        for(const auto& result:std::vector<std::pair<std::string,Mat>>{{"noisy",item.second},{"median",median},{"trimmed",trim}}) {
            std::string name=item.first+"_"+result.first; save(dir,name,result.second); images.push_back({name,result.second});
            double mse=std::pow(cv::norm(g,result.second,cv::NORM_L2),2)/double(g.total());
            metrics<<item.first<<","<<result.first<<","<<cv::PSNR(g,result.second)<<","<<mse<<"\n";
        }
    }
    save(dir,"original",g); montage(dir,images);
}

// 实验四：空间域锐化与边缘检测。
// 1) 3×3、sigma=0.8 高斯平滑抑制噪声；
// 2) 四邻域拉普拉斯核 [0,1,0; 1,-4,1; 0,1,0] 在浮点域卷积得 lap（有符号）；
// 3) 锐化公式 g = f - 0.8*lap（中心为正，拉普拉斯负响应处被加强），再转 8 位；
// 4) Canny(smooth, low=60, high=120, aperture=3, L2gradient=true) 得二值边缘图；
// 5) 拉普拉斯显示图加 128 偏移以区分正负响应，原始浮点 lap 存 laplacian.yml.gz。
void lab4(const Mat& g,const fs::path& dir) {
    Mat smooth,lap,f,sharp,edges;
    cv::GaussianBlur(g,smooth,{3,3},0.8); smooth.convertTo(f,CV_32F);
    Mat kernel=(cv::Mat_<float>(3,3)<<0,1,0,1,-4,1,0,1,0);
    cv::filter2D(f,lap,CV_32F,kernel); sharp=as8(f-0.8*lap);
    cv::Canny(smooth,edges,60,120,3,true);
    Mat signedView=as8(lap+128);
    save(dir,"original",g); save(dir,"smoothed",smooth); save(dir,"laplacian_signed",signedView);
    save(dir,"sharpened",sharp); save(dir,"canny",edges);
    cv::FileStorage storage((dir/"laplacian.yml.gz").string(),cv::FileStorage::WRITE); storage<<"laplacian"<<lap;
    montage(dir,{{"original",g},{"Gaussian sigma=0.8",smooth},{"Laplacian +128",signedView},{"sharp: f - 0.8*L",sharp},{"Canny 60/120",edges}});
}

// 实验五：频率域低通与高通滤波。
// 步骤：
// 1) 反射填充 32 像素，再扩展到 getOptimalDFTSize 返回的合适尺寸（本次 576×576），
//    既减小边界不连续，又让 FFT 在高效尺寸上执行；
// 2) DFT 得 F，D0 = 0.08*min(H,W) = 46.08 个频域格点；
// 3) 高斯低通 lowMask，高通 highMask = 1 - lowMask（互补）；
// 4) 各自乘频谱、逆变换并裁剪回原图 ROI；
// 5) 数值验证：未滤波往返重建误差、低通+高通互补重建误差均须 < 0.01 灰度级；
// 6) 保存频谱（log 显示）、低通、高通（+128 显示）、掩模（中心平移显示）；
//    浮点频谱与滤波结果存 frequency.yml.gz。
void lab5(const Mat& g,const fs::path& dir) {
    // 反射填充减小边界不连续，再扩展到适合 FFT 的尺寸。
    int border=32; Mat padded;
    int rows=cv::getOptimalDFTSize(g.rows+2*border), cols=cv::getOptimalDFTSize(g.cols+2*border);
    cv::copyMakeBorder(g,padded,border,rows-g.rows-border,border,cols-g.cols-border,cv::BORDER_REFLECT_101);
    Mat F=spectrum(padded); double cutoff=0.08*std::min(rows,cols);
    Mat lowMask=gaussianMask(padded.size(),cutoff),highMask=1-lowMask;
    cv::Rect roi(border,border,g.cols,g.rows);
    Mat low=inverseFiltered(F,lowMask)(roi).clone(),high=inverseFiltered(F,highMask)(roi).clone();
    Mat reconstructed; cv::idft(F,reconstructed,cv::DFT_REAL_OUTPUT|cv::DFT_SCALE);
    Mat originalFloat; g.convertTo(originalFloat,CV_32F);
    double reconstructionError=cv::norm(originalFloat,reconstructed(roi),cv::NORM_INF);
    double complementError=cv::norm(originalFloat,low+high,cv::NORM_INF);
    std::ofstream metrics(dir/"metrics.csv"); metrics<<"metric,value\ncutoff_bins,"<<cutoff<<"\nfft_rows,"<<rows<<"\nfft_cols,"<<cols<<"\nroundtrip_max_error,"<<reconstructionError<<"\ncomplement_max_error,"<<complementError<<"\n";
    require(reconstructionError<0.01 && complementError<0.01,"FFT 数值验证失败");
    Mat low8=as8(low),highView=as8(high+128),fftView=spectrumDisplay(F);
    save(dir,"original",g); save(dir,"spectrum",fftView); save(dir,"lowpass",low8); save(dir,"highpass_signed",highView);
    save(dir,"lowpass_mask",centered(as8(lowMask*255))); save(dir,"highpass_mask",centered(as8(highMask*255)));
    cv::FileStorage storage((dir/"frequency.yml.gz").string(),cv::FileStorage::WRITE);
    storage<<"spectrum"<<F<<"lowpass"<<low<<"highpass"<<high;
    montage(dir,{{"original",g},{"log FFT spectrum",fftView},{"Gaussian lowpass",low8},{"highpass +128",highView},{"lowpass mask",centered(as8(lowMask*255))},{"highpass mask",centered(as8(highMask*255))}});
}

// 将空间域 PSF（点扩散函数）转换为与给定 FFT 尺寸匹配的 OTF（光学传递函数）。
// 关键：把核中心循环移到 (0,0)（四象限互换）。
// 原因：频域乘积对应周期卷积，卷积核的原点必须在数组 (0,0)，否则结果会整体
// 平移半个核；而高斯核/运动核的“中心”原本位于 (w/2, h/2)。
// 实现：先零填充到 FFT 尺寸，再交换四个象限（与 centered 相同的映射），最后 DFT。
Mat psfToOtf(const Mat& psf, cv::Size size) {
    Mat padded=Mat::zeros(size,CV_32F);
    psf.copyTo(padded(cv::Rect(0,0,psf.cols,psf.rows)));
    // 把核中心移到 (0,0)，消除逆滤波时引入的整像素位移。
    int cx=psf.cols/2, cy=psf.rows/2;
    Mat q0=padded(cv::Rect(0,0,cx,cy));
    Mat q1=padded(cv::Rect(cx,0,size.width-cx,cy));
    Mat q2=padded(cv::Rect(0,cy,cx,size.height-cy));
    Mat q3=padded(cv::Rect(cx,cy,size.width-cx,size.height-cy));
    Mat tmp;
    q0.copyTo(tmp); q3.copyTo(q0); tmp.copyTo(q3);
    q1.copyTo(tmp); q2.copyTo(q1); tmp.copyTo(q2);
    Mat otf; cv::dft(padded,otf,cv::DFT_COMPLEX_OUTPUT); return otf;
}

// 模拟退化：反射填充 pad 像素后，在频域用 PSF 的 OTF 做卷积（即线性时不变模糊），
// 再逆变换并裁剪回原尺寸。复数乘法：(a+jb)(c+jd) = (ac-bd) + j(ad+bc)。
// 反射填充是为了缓解 DFT 隐含周期延拓造成的边界跳变；输出为浮点模糊图（未量化），
// 之后才叠加噪声并量化到 8 位。
Mat applyPsf(const Mat& g, const Mat& psf, int pad) {
    Mat padded;
    cv::copyMakeBorder(g,padded,pad,pad,pad,pad,cv::BORDER_REFLECT_101);
    Mat otf=psfToOtf(psf,padded.size());
    Mat f,F; padded.convertTo(f,CV_32F); cv::dft(f,F,cv::DFT_COMPLEX_OUTPUT);
    std::vector<Mat> planes; cv::split(F,planes);
    Mat re=planes[0].clone(), im=planes[1].clone();
    std::vector<Mat> hp; cv::split(otf,hp);
    planes[0]=re.mul(hp[0])-im.mul(hp[1]);   // 实部：ac - bd
    planes[1]=re.mul(hp[1])+im.mul(hp[0]);   // 虚部：ad + bc
    Mat filtered,out; cv::merge(planes,filtered);
    cv::idft(filtered,out,cv::DFT_REAL_OUTPUT|cv::DFT_SCALE);
    return out(cv::Rect(pad,pad,g.cols,g.rows)).clone();
}

// 频域维纳滤波复原：Ĥ = conj(H) / (|H|² + K)。
// 推导：最小化 E{|f - f̂|²} 得频域估计 F̂ = G·conj(H)/(|H|² + K)，其中 K 为
// 噪声功率谱与信号功率谱之比的经验常数（这里取 k）。
// 实现：对退化图（同样反射填充）求频谱 G，OTF 为 H；
//   |H|² = Re(H)² + Im(H)²；
//   G·conj(H) 的实部 = re*hr + im*hi，虚部 = im*hr - re*hi；
// 再逐频点除以 (|H|² + k)，逆变换并裁剪回原尺寸，返回浮点复原图。
// K 越大压制噪声越强但复原越保守；K 越小越接近逆滤波，但会放大噪声。
Mat wienerRestore(const Mat& g, const Mat& psf, double k, int pad) {
    Mat padded;
    cv::copyMakeBorder(g,padded,pad,pad,pad,pad,cv::BORDER_REFLECT_101);
    Mat otf=psfToOtf(psf,padded.size());
    std::vector<Mat> hp; cv::split(otf,hp);
    Mat mag2; cv::magnitude(hp[0],hp[1],mag2); mag2=mag2.mul(mag2);  // |H|²
    Mat denom=mag2+k;                                                 // 分母 |H|² + K
    Mat f,F; padded.convertTo(f,CV_32F); cv::dft(f,F,cv::DFT_COMPLEX_OUTPUT);
    std::vector<Mat> planes; cv::split(F,planes);
    Mat re=planes[0].clone(), im=planes[1].clone();
    planes[0]=(re.mul(hp[0])+im.mul(hp[1]))/denom;   // G·conj(H) 的实部 / 分母
    planes[1]=(im.mul(hp[0])-re.mul(hp[1]))/denom;   // G·conj(H) 的虚部 / 分母
    Mat filtered,out; cv::merge(planes,filtered);
    cv::idft(filtered,out,cv::DFT_REAL_OUTPUT|cv::DFT_SCALE);
    return out(cv::Rect(pad,pad,g.cols,g.rows)).clone();
}

// 实验六：数字图像复原。
// 1) 两种退化 PSF：
//    - 高斯模糊：21×21 可分离高斯核（sigma=4.0），由 1D 高斯向量外积得到；
//    - 运动模糊：21×21 核，沿水平方向 cv::line 画一条线段，各点权重 1/21（归一化）。
// 2) applyPsf 得到浮点模糊图；叠加 N(0, 2²) 高斯噪声模拟观测噪声；
// 3) 取 K=0.005 做维纳复原（噪声/信号功率比经验值）；
// 4) 保存模糊、加噪、复原（8 位）与 PSF 显示图；浮点结果存 restoration.yml.gz；
// 5) metrics.csv 记录 blurred / noisy / wiener 三阶段的 PSNR 与 MSE，
//    用 lambda record 统一对 8 位结果计算，便于比较复原带来的提升。
void lab6(const Mat& g,const fs::path& dir) {
    // 反射填充缓解周期延拓带来的边界振铃，pad 取 PSF 长度的 1.5 倍以上。
    const int pad=32;
    cv::RNG rng(2026);
    Mat gaussianPsf=cv::getGaussianKernel(21,4.0,CV_32F)*cv::getGaussianKernel(21,4.0,CV_32F).t();
    Mat motionPsf=Mat::zeros(21,21,CV_32F);
    cv::line(motionPsf,{0,10},{20,10},cv::Scalar(1.0/21),1);
    Mat gf=applyPsf(g,gaussianPsf,pad), mf=applyPsf(g,motionPsf,pad);
    Mat noiseG(g.size(),CV_32F),noiseM(g.size(),CV_32F);
    rng.fill(noiseG,cv::RNG::NORMAL,0,2.0);
    rng.fill(noiseM,cv::RNG::NORMAL,0,2.0);
    Mat gn=as8(gf+noiseG), mn=as8(mf+noiseM);
    const double k=0.005;
    Mat gr=wienerRestore(gn,gaussianPsf,k,pad), mr=wienerRestore(mn,motionPsf,k,pad);
    Mat g8=as8(gf), m8=as8(mf), gr8=as8(gr), mr8=as8(mr);
    save(dir,"original",g);
    save(dir,"gaussian_blur",g8); save(dir,"gaussian_noisy",gn); save(dir,"gaussian_restored",gr8);
    save(dir,"motion_blur",m8); save(dir,"motion_noisy",mn); save(dir,"motion_restored",mr8);
    save(dir,"gaussian_psf",displayRange(gaussianPsf));
    save(dir,"motion_psf",displayRange(motionPsf));
    cv::FileStorage storage((dir/"restoration.yml.gz").string(),cv::FileStorage::WRITE);
    storage<<"gaussian_psf"<<gaussianPsf<<"motion_psf"<<motionPsf
           <<"gaussian_blur_float"<<gf<<"motion_blur_float"<<mf
           <<"gaussian_restored_float"<<gr<<"motion_restored_float"<<mr;
    std::ofstream metrics(dir/"metrics.csv");
    metrics<<"degradation,stage,psnr_db,mse\n";
    auto record=[&](const std::string& kind,const std::string& stage,const Mat& result){
        Mat r8; if(result.type()==CV_8U) r8=result; else r8=as8(result);
        double mse=std::pow(cv::norm(g,r8,cv::NORM_L2),2)/double(g.total());
        metrics<<kind<<","<<stage<<","<<cv::PSNR(g,r8)<<","<<mse<<"\n";
    };
    record("gaussian","blurred",g8); record("gaussian","noisy",gn); record("gaussian","wiener",gr8);
    record("motion","blurred",m8); record("motion","noisy",mn); record("motion","wiener",mr8);
    montage(dir,{{"original",g},{"gaussian blur",g8},{"gaussian +noise",gn},{"wiener (gauss)",gr8},
                 {"motion blur",m8},{"motion +noise",mn},{"wiener (motion)",mr8},
                 {"gaussian PSF",displayRange(gaussianPsf)},{"motion PSF",displayRange(motionPsf)}});
}

// YCrCb 肤色阈值（ITU-R BT.601）：常见光照下 Cr∈[133,173]，Cb∈[77,127]。
// Y 通道不限（0..255）以兼容不同亮度；cvtColor 后各通道排列为 [Y, Cr, Cb]，
// cv::inRange 对三通道同时设上下界，返回 8 位掩模（255=皮肤，0=非皮肤）。
Mat skinMaskYCrCb(const Mat& color) {
    Mat ycc; cv::cvtColor(color,ycc,cv::COLOR_BGR2YCrCb);
    std::vector<Mat> ch; cv::split(ycc,ch);
    Mat mask;
    cv::inRange(ycc,cv::Scalar(0,133,77),cv::Scalar(255,173,127),mask);
    return mask;
}

// 实验七：人脸皮肤颜色分层。
// 步骤：
// 1) 要求 3 通道彩色输入；5×5、sigma=1.0 高斯预平滑，抑制细碎纹理造成的误检；
// 2) YCrCb 阈值得到二值肤色掩模；
// 3) 7×7 椭圆结构元：先开运算（腐蚀后膨胀）去除孤立小噪点，再闭运算（膨胀后
//    腐蚀）填补小孔洞；
// 4) skinOnly：用掩模把非皮肤区置黑，只保留皮肤原色；
// 5) 取 Cr 通道，按 Cr<140 / 140..154 / >=155 把皮肤像素分为偏冷、中间、偏暖三层
//    （索引 0/1/2），分别着以青蓝、橙、红三色（palette 按 BGR 存储）；
// 6) overlay：灰度背景×0.4 + 原图×0.6 作为底图，再把三层着色覆盖到皮肤区；
// 7) 保存各图、统计总像素/皮肤像素/占比/三层计数到 metrics.csv，
//    并拼接 8 图对比图（含 Y、Cr、Cb 三个分量灰度图）。
void lab7(const Mat& color,const fs::path& dir) {
    require(color.channels()==3,"实验七需要彩色输入");
    Mat blur; cv::GaussianBlur(color,blur,{5,5},1.0);
    Mat mask=skinMaskYCrCb(blur);
    // 形态学开闭运算去除细小噪点、填补孔洞。
    Mat kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{7,7});
    cv::morphologyEx(mask,mask,cv::MORPH_OPEN,kernel);
    cv::morphologyEx(mask,mask,cv::MORPH_CLOSE,kernel);
    Mat skinOnly=Mat::zeros(color.size(),color.type());
    color.copyTo(skinOnly,mask);   // 带掩模拷贝：仅皮肤区保留彩色，其余为 0
    // 依据 Cr 值把皮肤像素分为三层，便于观察不同红润程度。
    Mat ycc; cv::cvtColor(color,ycc,cv::COLOR_BGR2YCrCb);
    std::vector<Mat> ch; cv::split(ycc,ch);
    Mat cr=ch[1];
    Mat layers=Mat::zeros(color.size(),CV_8UC3);
    int counts[3]={0,0,0};
    // palette 为 BGR 三元组，依次对应 偏冷(青蓝)/中间(橙)/偏暖(红)。
    const cv::Vec3b palette[3]={{220,200,60},{80,160,240},{80,80,230}};
    for(int y=0;y<color.rows;++y) for(int x=0;x<color.cols;++x) {
        if(mask.at<uchar>(y,x)==0) continue;   // 非皮肤像素不着色
        int v=cr.at<uchar>(y,x);
        int idx=(v<140)?0:((v<155)?1:2);       // 按 Cr 值划分三层
        ++counts[idx];
        layers.at<cv::Vec3b>(y,x)=palette[idx];
    }
    // 仅在非皮肤区域保留灰度背景，便于对照。
    Mat grayBG; cv::cvtColor(color,grayBG,cv::COLOR_BGR2GRAY);
    cv::cvtColor(grayBG,grayBG,cv::COLOR_GRAY2BGR);
    Mat overlay=grayBG*0.4+color*0.6;   // 8 位饱和合成：暗化原图作底
    layers.copyTo(overlay,mask);        // 皮肤区再覆盖三层伪彩色
    save(dir,"original",color);
    save(dir,"skin_mask",mask);
    save(dir,"skin_only",skinOnly);
    save(dir,"skin_layers",layers);
    save(dir,"skin_overlay",overlay);
    int total=int(color.total());
    int skinPixels=cv::countNonZero(mask);
    std::ofstream metrics(dir/"metrics.csv");
    metrics<<"metric,value\n"
           <<"image_width,"<<color.cols<<"\n"
           <<"image_height,"<<color.rows<<"\n"
           <<"skin_pixels,"<<skinPixels<<"\n"
           <<"skin_ratio,"<<double(skinPixels)/total<<"\n"
           <<"layer_cool,"<<counts[0]<<"\n"
           <<"layer_mid,"<<counts[1]<<"\n"
           <<"layer_warm,"<<counts[2]<<"\n";
    montage(dir,{{"original",color},{"skin mask",mask},{"skin only",skinOnly},
                 {"Cr layers (3)",layers},{"overlay",overlay},{"Y",ch[0]},{"Cr",ch[1]},{"Cb",ch[2]}});
}

// 算法自检：不依赖外部图像，验证各算法的数学不变量，由 CTest / --self-test 调用。
void selfTest() {
    // 1) 构造 0..255 的灰度斜坡，验证 gamma=1 恒等、与自身规定化恒等。
    Mat ramp(16,16,CV_8U);
    for(int i=0;i<256;++i) ramp.at<uchar>(i/16,i%16)=uchar(i);
    require(cv::norm(ramp,gammaCorrect(ramp,1),cv::NORM_INF)==0,"伽马恒等测试失败");
    require(cv::norm(ramp,matchHistogram(ramp,ramp),cv::NORM_INF)==0,"规定化恒等测试失败");
    // 2) 常量图经截尾均值应保持不变；单点脉冲应被完全剔除。
    Mat constant(17,19,CV_8U,cv::Scalar(80));
    require(cv::norm(constant,trimmedMean(constant),cv::NORM_INF)==0,"排序滤波常量测试失败");
    constant.at<uchar>(8,9)=255;
    require(trimmedMean(constant).at<uchar>(8,9)==80,"排序滤波脉冲测试失败");
    // 3) 奇×奇、偶×偶尺寸各测一次：
    //    低通+高通互补重建 = 原图；常量图经高通 ≈ 0；经低通 ≈ 常量。
    for(cv::Size size:{cv::Size(19,17),cv::Size(20,18)}) {
        Mat a(size,CV_8U); cv::RNG rng(1); rng.fill(a,cv::RNG::UNIFORM,0,256);
        Mat F=spectrum(a),m=gaussianMask(size,3),af; a.convertTo(af,CV_32F);
        Mat l=inverseFiltered(F,m),h=inverseFiltered(F,1-m);
        require(cv::norm(af,l+h,cv::NORM_INF)<0.01,"奇偶尺寸频域重建测试失败");
        Mat dc(size,CV_8U,cv::Scalar(80)); Mat dcF=spectrum(dc);
        require(cv::norm(inverseFiltered(dcF,1-m),cv::NORM_INF)<0.01,"高通直流抑制测试失败");
        require(cv::norm(inverseFiltered(dcF,m),Mat(size,CV_32F,cv::Scalar(80)),cv::NORM_INF)<0.01,"低通常量保持测试失败");
    }
    // 4) 维纳滤波在平滑输入上应显著改善 PSNR；选择平滑图避开高频噪声的过度放大。
    //    仅取中心 32×32 ROI（避开填充边界），要求提升至少 2 dB。
    {
        Mat src(64,64,CV_8U);
        for(int y=0;y<64;++y) for(int x=0;x<64;++x)
            src.at<uchar>(y,x)=cv::saturate_cast<uchar>(128+80*std::sin(x*0.1)+40*std::cos(y*0.08));
        Mat psf=cv::getGaussianKernel(9,2.0,CV_32F)*cv::getGaussianKernel(9,2.0,CV_32F).t();
        Mat blurred=applyPsf(src,psf,16);
        Mat blurred8=as8(blurred);
        Mat restored=as8(wienerRestore(blurred8,psf,1e-3,16));
        cv::Rect roi(16,16,32,32);
        double before=cv::PSNR(src(roi),blurred8(roi));
        double after=cv::PSNR(src(roi),restored(roi));
        require(after>before+2.0,"维纳滤波未改善 PSNR");
    }
    // 5) 肤色掩模应显著响应典型皮肤色（BGR 取偏暖色），并对蓝色背景保持为零。
    {
        Mat patch(20,20,CV_8UC3,cv::Scalar(140,160,200)); // 偏肤色
        Mat blue(20,20,CV_8UC3,cv::Scalar(220,60,30));    // 偏蓝
        Mat ms=skinMaskYCrCb(patch), mb=skinMaskYCrCb(blue);
        require(cv::countNonZero(ms)==400,"肤色掩模未识别肤色色块");
        require(cv::countNonZero(mb)==0,"肤色掩模误识别蓝色背景");
    }
    std::cout<<"算法检查全部通过\n";
}

// 程序入口：解析命令行，读取输入，按实验编号调度 lab1()～lab7()。
// 默认参数：input=data/4.2.07.tiff，reference=data/lena512.BMP，out=results，lab=0（全部）。
// 实验七的人脸图固定读取 data/4.2.04.tiff（经典彩色 Lena）。
int main(int argc,char** argv) {
    try {
        std::string input="data/4.2.07.tiff",reference="data/lena512.BMP",out="results"; int lab=0;
        for(int i=1;i<argc;++i) {
            std::string arg=argv[i];
            if(arg=="--self-test") {selfTest(); return 0;}
            if(arg=="--help") {std::cout<<"image_labs [--lab 0..7] [--input 图像] [--reference 参考图] [--output 目录]\n0 表示依次运行全部实验；默认读取 data/4.2.07.tiff\n"; return 0;}
            require(i+1<argc,"选项缺少参数："+arg); std::string value=argv[++i];
            if(arg=="--input") input=value;
            else if(arg=="--reference") reference=value;
            else if(arg=="--output") out=value;
            else if(arg=="--lab") {size_t pos=0; lab=std::stoi(value,&pos); require(pos==value.size()&&lab>=0&&lab<=7,"实验编号应为 0..7");}
            else throw std::runtime_error("未知选项："+arg);
        }
        // 读取彩色图和（实验 0/1 时）参考灰度图，均检查是否成功。
        Mat color=cv::imread(input,cv::IMREAD_COLOR); require(!color.empty(),"无法读取图像："+input);
        Mat ref;
        if(lab==0||lab==1) {ref=cv::imread(reference,cv::IMREAD_GRAYSCALE); require(!ref.empty(),"无法读取参考图："+reference);}
        fs::create_directories(out);
        // 记录运行清单：OpenCV 版本、输入绝对路径、尺寸、实验编号与随机种子。
        std::ofstream manifest(fs::path(out)/"run.txt");
        manifest<<"OpenCV="<<CV_VERSION<<"\ninput="<<fs::absolute(input)<<"\nreference="<<fs::absolute(reference)<<"\nsize="<<color.cols<<"x"<<color.rows<<"\nlab="<<lab<<"\nseed=2026\n";
        Mat g=gray(color);
        for(int n=1;n<=7;++n) if(lab==0||lab==n) {
            fs::path dir=fs::path(out)/("lab"+std::to_string(n)); fs::create_directories(dir);
            if(n==1) {fs::create_directories(dir/"histograms");lab1(color,ref,dir);}
            if(n==2) lab2(g,dir);
            if(n==3) lab3(g,dir);
            if(n==4) lab4(g,dir);
            if(n==5) lab5(g,dir);
            if(n==6) lab6(g,dir);
            if(n==7) {
                // 实验七使用经典彩色人脸图 4.2.04.tiff（Lena）。
                Mat face=cv::imread("data/4.2.04.tiff",cv::IMREAD_COLOR);
                require(!face.empty(),"无法读取人脸图 data/4.2.04.tiff");
                lab7(face,dir);
            }
            std::cout<<"实验"<<n<<"完成："<<dir<<"\n";
        }
    } catch(const std::exception& e) {std::cerr<<"错误："<<e.what()<<"\n";return 1;}
}
