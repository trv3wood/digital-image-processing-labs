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

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
Mat gray(const Mat& input) {
    Mat result;
    if (input.channels() == 1) result = input.clone();
    else cv::cvtColor(input, result, cv::COLOR_BGR2GRAY);
    return result;
}
Mat as8(const Mat& input) {
    Mat out; input.convertTo(out, CV_8U); return out;
}
Mat displayRange(const Mat& input) {
    Mat out; cv::normalize(input, out, 0, 255, cv::NORM_MINMAX, CV_8U); return out;
}
void save(const fs::path& dir, const std::string& name, const Mat& image) {
    require(cv::imwrite((dir / (name + ".png")).string(), image), "图像保存失败：" + name);
}
// 对比图使用英文标签，避免 OpenCV 内置字体无法显示中文。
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
std::array<double,256> histogram(const Mat& image) {
    std::array<double,256> h{};
    for(int y=0;y<image.rows;++y) for(int x=0;x<image.cols;++x) ++h[image.at<uchar>(y,x)];
    for(auto& v:h) v/=double(image.total());
    return h;
}
Mat histPlot(const Mat& image) {
    auto h=histogram(image); double peak=*std::max_element(h.begin(),h.end());
    Mat plot(220,512,CV_8U,cv::Scalar(255));
    for(int i=0;i<256;++i) cv::line(plot,{2*i,219},{2*i,219-cvRound(h[i]/peak*200)},cv::Scalar(0),2);
    return plot;
}
// 以累计分布最接近原则构造单调灰度映射，实现参考图直方图规定化。
Mat matchHistogram(const Mat& source, const Mat& reference) {
    auto s=histogram(source), r=histogram(reference);
    for(int i=1;i<256;++i) {s[i]+=s[i-1]; r[i]+=r[i-1];}
    Mat lut(1,256,CV_8U);
    int j=0;
    for(int i=0;i<256;++i) {
        while(j<255 && r[j]<s[i]) ++j;
        int k=j;
        if(j>0 && std::abs(r[j-1]-s[i])<std::abs(r[j]-s[i])) k=j-1;
        lut.at<uchar>(i)=uchar(k);
    }
    Mat out; cv::LUT(source,lut,out); return out;
}
Mat gammaCorrect(const Mat& source, double gamma) {
    require(std::isfinite(gamma)&&gamma>0,"伽马必须是正有限数");
    Mat lut(1,256,CV_8U), out;
    for(int i=0;i<256;++i) lut.at<uchar>(i)=cv::saturate_cast<uchar>(255*std::pow(i/255.0,gamma));
    cv::LUT(source,lut,out); return out;
}
// 5×5 邻域升序排列，去掉最低和最高各四个值，再平均剩余十七个值。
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
Mat gaussianNoise(const Mat& source, cv::RNG& rng) {
    Mat f,noise(source.size(),CV_32F); source.convertTo(f,CV_32F);
    rng.fill(noise,cv::RNG::NORMAL,0,20); return as8(f+noise);
}
Mat saltPepper(const Mat& source, cv::RNG& rng) {
    Mat out=source.clone();
    for(int y=0;y<out.rows;++y) for(int x=0;x<out.cols;++x) {
        double u=rng.uniform(0.0,1.0);
        if(u<0.025) out.at<uchar>(y,x)=0;
        else if(u<0.05) out.at<uchar>(y,x)=255;
    }
    return out;
}
// DFT 保持直流分量在左上角；滤波距离使用环绕频率坐标，兼容奇数尺寸。
Mat spectrum(const Mat& source) {
    Mat f,F; source.convertTo(f,CV_32F); cv::dft(f,F,cv::DFT_COMPLEX_OUTPUT); return F;
}
Mat gaussianMask(cv::Size size,double cutoff) {
    Mat mask(size,CV_32F);
    for(int y=0;y<size.height;++y) for(int x=0;x<size.width;++x) {
        double u=std::min(x,size.width-x), v=std::min(y,size.height-y);
        mask.at<float>(y,x)=float(std::exp(-(u*u+v*v)/(2*cutoff*cutoff)));
    }
    return mask;
}
Mat inverseFiltered(const Mat& F,const Mat& mask) {
    std::vector<Mat> planes; cv::split(F,planes);
    planes[0]=planes[0].mul(mask); planes[1]=planes[1].mul(mask);
    Mat filtered,out; cv::merge(planes,filtered);
    cv::idft(filtered,out,cv::DFT_REAL_OUTPUT|cv::DFT_SCALE); return out;
}
Mat centered(const Mat& source) {
    Mat out(source.size(),source.type());
    for(int y=0;y<source.rows;++y) for(int x=0;x<source.cols;++x)
        out.at<uchar>((y+source.rows/2)%source.rows,(x+source.cols/2)%source.cols)=source.at<uchar>(y,x);
    return out;
}
Mat spectrumDisplay(const Mat& F) {
    std::vector<Mat> planes; cv::split(F,planes); Mat magnitude;
    cv::magnitude(planes[0],planes[1],magnitude); magnitude+=1; cv::log(magnitude,magnitude);
    return centered(displayRange(magnitude));
}
void lab1(const Mat& color,const Mat& reference,const fs::path& dir) {
    Mat g=gray(color), equalized,matched=matchHistogram(g,reference),bright,contrast,hsv,saturated,ycc;
    cv::equalizeHist(g,equalized); color.convertTo(bright,CV_8U,1,35); color.convertTo(contrast,CV_8U,1.4,-51);
    cv::cvtColor(color,hsv,cv::COLOR_BGR2HSV); std::vector<Mat> c; cv::split(hsv,c);
    c[1].convertTo(c[1],CV_8U,1.5); cv::merge(c,hsv); cv::cvtColor(hsv,saturated,cv::COLOR_HSV2BGR);
    cv::cvtColor(color,ycc,cv::COLOR_BGR2YCrCb); cv::split(ycc,c); cv::equalizeHist(c[0],c[0]);
    cv::merge(c,ycc); Mat colorEq; cv::cvtColor(ycc,colorEq,cv::COLOR_YCrCb2BGR);
    std::vector<std::pair<std::string,Mat>> images={{"original",color},{"gray",g},{"brightness +35",bright},{"contrast 1.4",contrast},{"saturation x1.5",saturated},{"equalized Y",colorEq},{"equalized",equalized},{"reference",reference},{"matched",matched}};
    for(const auto& item:images) save(dir,item.first,item.second);
    montage(dir,images);
    montage(dir / "histograms",{{"source histogram",histPlot(g)},{"equalized histogram",histPlot(equalized)},{"matched histogram",histPlot(matched)},{"reference histogram",histPlot(reference)}});
}
void lab2(const Mat& g,const fs::path& dir) {
    std::vector<std::pair<std::string,Mat>> images={{"original",g}};
    for(double gamma:{0.4,0.7,1.0,1.5,2.5}) {
        std::string name="gamma_"+std::to_string(gamma).substr(0,3);
        Mat result=gammaCorrect(g,gamma); save(dir,name,result); images.push_back({name,result});
    }
    montage(dir,images);
}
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
// 将线性卷积核转换为与给定尺寸匹配的频域响应，用于维纳滤波。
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
// 以反射边界延拓后施加指定 PSF，退化在浮点域完成，再量化到 8 位。
Mat applyPsf(const Mat& g, const Mat& psf, int pad) {
    Mat padded;
    cv::copyMakeBorder(g,padded,pad,pad,pad,pad,cv::BORDER_REFLECT_101);
    Mat otf=psfToOtf(psf,padded.size());
    Mat f,F; padded.convertTo(f,CV_32F); cv::dft(f,F,cv::DFT_COMPLEX_OUTPUT);
    std::vector<Mat> planes; cv::split(F,planes);
    Mat re=planes[0].clone(), im=planes[1].clone();
    std::vector<Mat> hp; cv::split(otf,hp);
    planes[0]=re.mul(hp[0])-im.mul(hp[1]);
    planes[1]=re.mul(hp[1])+im.mul(hp[0]);
    Mat filtered,out; cv::merge(planes,filtered);
    cv::idft(filtered,out,cv::DFT_REAL_OUTPUT|cv::DFT_SCALE);
    return out(cv::Rect(pad,pad,g.cols,g.rows)).clone();
}
// 频域维纳滤波：Ĥ = conj(H) / (|H|² + K)。
Mat wienerRestore(const Mat& g, const Mat& psf, double k, int pad) {
    Mat padded;
    cv::copyMakeBorder(g,padded,pad,pad,pad,pad,cv::BORDER_REFLECT_101);
    Mat otf=psfToOtf(psf,padded.size());
    std::vector<Mat> hp; cv::split(otf,hp);
    Mat mag2; cv::magnitude(hp[0],hp[1],mag2); mag2=mag2.mul(mag2);
    Mat denom=mag2+k;
    Mat f,F; padded.convertTo(f,CV_32F); cv::dft(f,F,cv::DFT_COMPLEX_OUTPUT);
    std::vector<Mat> planes; cv::split(F,planes);
    Mat re=planes[0].clone(), im=planes[1].clone();
    planes[0]=(re.mul(hp[0])+im.mul(hp[1]))/denom;
    planes[1]=(im.mul(hp[0])-re.mul(hp[1]))/denom;
    Mat filtered,out; cv::merge(planes,filtered);
    cv::idft(filtered,out,cv::DFT_REAL_OUTPUT|cv::DFT_SCALE);
    return out(cv::Rect(pad,pad,g.cols,g.rows)).clone();
}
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
// YCrCb 肤色阈值（ITU-R BT.601），常见光照下 Cr∈[133,173]，Cb∈[77,127]。
Mat skinMaskYCrCb(const Mat& color) {
    Mat ycc; cv::cvtColor(color,ycc,cv::COLOR_BGR2YCrCb);
    std::vector<Mat> ch; cv::split(ycc,ch);
    Mat mask;
    cv::inRange(ycc,cv::Scalar(0,133,77),cv::Scalar(255,173,127),mask);
    return mask;
}
void lab7(const Mat& color,const fs::path& dir) {
    require(color.channels()==3,"实验七需要彩色输入");
    Mat blur; cv::GaussianBlur(color,blur,{5,5},1.0);
    Mat mask=skinMaskYCrCb(blur);
    // 形态学开闭运算去除细小噪点、填补孔洞。
    Mat kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,{7,7});
    cv::morphologyEx(mask,mask,cv::MORPH_OPEN,kernel);
    cv::morphologyEx(mask,mask,cv::MORPH_CLOSE,kernel);
    Mat skinOnly=Mat::zeros(color.size(),color.type());
    color.copyTo(skinOnly,mask);
    // 依据 Cr 值把皮肤像素分为三层，便于观察不同红润程度。
    Mat ycc; cv::cvtColor(color,ycc,cv::COLOR_BGR2YCrCb);
    std::vector<Mat> ch; cv::split(ycc,ch);
    Mat cr=ch[1];
    Mat layers=Mat::zeros(color.size(),CV_8UC3);
    int counts[3]={0,0,0};
    const cv::Vec3b palette[3]={{220,200,60},{80,160,240},{80,80,230}}; // BGR: 黄/蓝/红
    for(int y=0;y<color.rows;++y) for(int x=0;x<color.cols;++x) {
        if(mask.at<uchar>(y,x)==0) continue;
        int v=cr.at<uchar>(y,x);
        int idx=(v<140)?0:((v<155)?1:2);
        ++counts[idx];
        layers.at<cv::Vec3b>(y,x)=palette[idx];
    }
    // 仅在非皮肤区域保留灰度背景，便于对照。
    Mat grayBG; cv::cvtColor(color,grayBG,cv::COLOR_BGR2GRAY);
    cv::cvtColor(grayBG,grayBG,cv::COLOR_GRAY2BGR);
    Mat overlay=grayBG*0.4+color*0.6;
    layers.copyTo(overlay,mask);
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
void selfTest() {
    Mat ramp(16,16,CV_8U);
    for(int i=0;i<256;++i) ramp.at<uchar>(i/16,i%16)=uchar(i);
    require(cv::norm(ramp,gammaCorrect(ramp,1),cv::NORM_INF)==0,"伽马恒等测试失败");
    require(cv::norm(ramp,matchHistogram(ramp,ramp),cv::NORM_INF)==0,"规定化恒等测试失败");
    Mat constant(17,19,CV_8U,cv::Scalar(80));
    require(cv::norm(constant,trimmedMean(constant),cv::NORM_INF)==0,"排序滤波常量测试失败");
    constant.at<uchar>(8,9)=255;
    require(trimmedMean(constant).at<uchar>(8,9)==80,"排序滤波脉冲测试失败");
    for(cv::Size size:{cv::Size(19,17),cv::Size(20,18)}) {
        Mat a(size,CV_8U); cv::RNG rng(1); rng.fill(a,cv::RNG::UNIFORM,0,256);
        Mat F=spectrum(a),m=gaussianMask(size,3),af; a.convertTo(af,CV_32F);
        Mat l=inverseFiltered(F,m),h=inverseFiltered(F,1-m);
        require(cv::norm(af,l+h,cv::NORM_INF)<0.01,"奇偶尺寸频域重建测试失败");
        Mat dc(size,CV_8U,cv::Scalar(80)); Mat dcF=spectrum(dc);
        require(cv::norm(inverseFiltered(dcF,1-m),cv::NORM_INF)<0.01,"高通直流抑制测试失败");
        require(cv::norm(inverseFiltered(dcF,m),Mat(size,CV_32F,cv::Scalar(80)),cv::NORM_INF)<0.01,"低通常量保持测试失败");
    }
    // 维纳滤波在平滑输入上应显著改善 PSNR；选择平滑图避开高频噪声的过度放大。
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
    // 肤色掩模应显著响应典型皮肤色（BGR 取偏暖色），并对蓝色背景保持为零。
    {
        Mat patch(20,20,CV_8UC3,cv::Scalar(140,160,200)); // 偏肤色
        Mat blue(20,20,CV_8UC3,cv::Scalar(220,60,30));    // 偏蓝
        Mat ms=skinMaskYCrCb(patch), mb=skinMaskYCrCb(blue);
        require(cv::countNonZero(ms)==400,"肤色掩模未识别肤色色块");
        require(cv::countNonZero(mb)==0,"肤色掩模误识别蓝色背景");
    }
    std::cout<<"算法检查全部通过\n";
}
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
        Mat color=cv::imread(input,cv::IMREAD_COLOR); require(!color.empty(),"无法读取图像："+input);
        Mat ref;
        if(lab==0||lab==1) {ref=cv::imread(reference,cv::IMREAD_GRAYSCALE); require(!ref.empty(),"无法读取参考图："+reference);}
        fs::create_directories(out);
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
