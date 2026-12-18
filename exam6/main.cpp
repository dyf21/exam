#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <sys/stat.h>

using namespace cv;
using namespace std;

struct Params {
    int hueMin = 15, hueMax = 100;
   int sMin = 15, sMax = 200;
    int vMin = 40;
    double exgMin = 12;
    double exgCap = 24;
   int closeKernel = 9;
    int openKernel = 3;
    double minArea = 150;
    double medCirc = 0.65;
    double medFill = 0.55;
    double minCirc = 0.55;
    double minFill = 0.45;
   double minConv = 0.78;
    double maxAspect = 1.6;
    double rLow = 0.28;
    double rHigh = 1.45;
    double maxS = 185;
    double strictS = 170;
    double strictCirc = 0.60;
    double strictFill = 0.58;
    double hueMinS = 29;
    double coreCover = 0.78;
    double coverA = 0.42;
  double mergeLow = 1.5;
    double mergeHigh = 30.0;
    double mergeAspect = 2.6;
  double mergeFill = 0.42;
    double mergeConv = 0.72;
    double peakMin = 0.35;
    double peakMax = 1.6;
    double regionMax = 1.45;
    double minFrag = 0.40;
    int fallbackMax = 6;
};
double robustMedArea(vector<double> areas) {
    sort(areas.begin(), areas.end());
    int bestCnt = 0;
    double bestMed = areas[areas.size() / 2];
    for (size_t i = 0; i < areas.size(); i++) {
        vector<double> cluster;
        for (size_t j = 0; j < areas.size(); j++) {
            if (areas[j] >= areas[i] * 0.7 && areas[j] <= areas[i] * 1.4)
                cluster.push_back(areas[j]);
        }
        if ((int)cluster.size() > bestCnt) {
            bestCnt = (int)cluster.size();
            sort(cluster.begin(), cluster.end());
            bestMed = cluster[cluster.size() / 2];
        }
    }
    return bestMed;
}
double greenCoverage(const Mat& mask, Point2f c, float r) {
    if (r < 2) return 0;
    int x0 = max(0, (int)(c.x - r)), y0 = max(0, (int)(c.y - r));
    int x1 = min(mask.cols - 1, (int)(c.x + r));
    int y1 = min(mask.rows - 1, (int)(c.y + r));
    if (x1 <= x0 || y1 <= y0) return 0;
    Mat roi = mask(Rect(x0, y0, x1 - x0, y1 - y0));
    Mat cm = Mat::zeros(roi.size(), CV_8U);
    circle(cm, Point((int)c.x - x0, (int)c.y - y0), (int)r, Scalar(255), -1);
    int total = countNonZero(cm);
    if (total <= 0) return 0;
    Mat a;
    bitwise_and(roi, cm, a);
    return (double)countNonZero(a) / total;
}

int detectOne(const string& inPath, const string& outPath) {
    Mat src = imread(inPath, IMREAD_COLOR);
    if (src.empty()) { cerr << "  [跳过] 无法读取: " << inPath << endl; return -1; }
    Mat display = src.clone();

    vector<Mat> ch;
    split(src, ch);
    Mat R16, G16, B16;
    ch[2].convertTo(R16, CV_16S);
    ch[1].convertTo(G16, CV_16S);
    ch[0].convertTo(B16, CV_16S);
    Mat exg = 2 * G16 - R16 - B16;
    Mat exg8;
    exg.convertTo(exg8, CV_8U, 0.5, 0);

    Mat hsv;
    cvtColor(src, hsv, COLOR_BGR2HSV);
    Mat hueMask;
    inRange(hsv, Scalar(Params().hueMin, Params().sMin, Params().vMin),
                  Scalar(Params().hueMax, Params().sMax, 255), hueMask);

    Mat mask;
    double otsuThr = threshold(exg8, mask, 0, 255,
                               THRESH_BINARY | THRESH_OTSU);
    double thr = min(max(otsuThr, Params().exgMin), Params().exgCap);
    threshold(exg8, mask, thr, 255, THRESH_BINARY);
    bitwise_and(mask, hueMask, mask);

    Mat kClose = getStructuringElement(MORPH_ELLIPSE,
                                       Size(Params().closeKernel, Params().closeKernel));
    Mat kOpen = getStructuringElement(MORPH_ELLIPSE,
                                      Size(Params().openKernel, Params().openKernel));
    morphologyEx(mask, mask, MORPH_CLOSE, kClose);
    morphologyEx(mask, mask, MORPH_OPEN, kOpen);
    imwrite(outPath + "_mask.jpg", mask);

    vector<vector<Point>> contours;
    findContours(mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    vector<double> cand;
    for (auto& c : contours) {
        double area = contourArea(c);
        if (area < Params().minArea) continue;
        double peri = arcLength(c, true);
        if (peri < 1e-3) continue;
        double circ = 4 * CV_PI * area / (peri * peri);
        if (circ < Params().medCirc) continue;
        Point2f cc; float rr;
        minEnclosingCircle(c, cc, rr);
        if (rr < 1) continue;
        if (area / (CV_PI * rr * rr) < Params().medFill) continue;
        cand.push_back(area);
    }
    if (cand.empty()) {
        for (auto& c : contours) {
            double a = contourArea(c);
            if (a > Params().minArea) cand.push_back(a);
        }
        if (cand.empty()) { imwrite(outPath, display); return 0; }
    }
    double medArea = robustMedArea(cand);
    double medR = sqrt(medArea / CV_PI);

    int total = 0;
    int idx = 0;
    for (auto& c : contours) {
        double area = contourArea(c);
        if (area < Params().minArea) continue;

        double peri = arcLength(c, true);
        if (peri < 1e-3) continue;
        double circ = 4 * CV_PI * area / (peri * peri);
        vector<Point> hull;
        convexHull(c, hull);
        double hullArea = contourArea(hull);
        double conv = (hullArea > 0) ? area / hullArea : 0;
        Rect br = boundingRect(c);
        double aspect = (double)max(br.width, br.height) /
                        (double)max(1, min(br.width, br.height));
        Point2f cc; float rr;
        minEnclosingCircle(c, cc, rr);
        double fill = (rr > 0) ? area / (CV_PI * rr * rr) : 0;
        double rEq = sqrt(area / CV_PI);

        bool okA = circ >= Params().minCirc && fill >= Params().minFill &&
                   conv >= Params().minConv && aspect <= Params().maxAspect &&
                  rEq >= Params().rLow * medR && rEq <= Params().rHigh * medR &&
                   greenCoverage(mask, cc, rr * 0.8f) >= Params().coverA;

        if (okA) {
            Mat fillMask = Mat::zeros(br.size(), CV_8U);
            vector<Point> shifted;
             for (auto& p : c) shifted.push_back(Point(p.x - br.x, p.y - br.y));
            drawContours(fillMask, vector<vector<Point>>{shifted}, -1, Scalar(255), -1);
            Scalar ms = mean(hsv(br), fillMask);

            bool solidCore = greenCoverage(mask, cc, rr * 0.45f) >= Params().coreCover;
           bool hueOK = ms[0] >= Params().hueMinS;
            bool colorOK = hueOK && ((ms[1] <= Params().strictS) ||
                           (ms[1] <= Params().maxS &&
                            circ >= Params().strictCirc && fill >= Params().strictFill));
            if (solidCore && colorOK) {
                idx++;
                total++;
                circle(display, Point((int)cc.x, (int)cc.y), (int)rr,
                       Scalar(0, 0, 255), 2, LINE_AA);
                putText(display, to_string(idx),
                        Point((int)(cc.x - rr), max(0, (int)(cc.y - rr) - 4)),
                    FONT_HERSHEY_SIMPLEX, 0.55, Scalar(0, 0, 255), 2, LINE_AA);
            }
            continue;
        }

        Mat fullMask = Mat::zeros(br.size(), CV_8U);
        vector<Point> fullShift;
        for (auto& p : c) fullShift.push_back(Point(p.x - br.x, p.y - br.y));
        drawContours(fullMask, vector<vector<Point>>{fullShift}, -1, Scalar(255), -1);
        Scalar blobHsv = mean(hsv(br), fullMask);

        bool blobSolid = greenCoverage(mask, cc, rr * 0.55f) >= Params().coreCover;
        bool looksLikeBalls = aspect <= Params().mergeAspect &&
                              fill >= Params().mergeFill &&
                              conv >= Params().mergeConv &&
                              blobSolid &&
                              blobHsv[1] <= Params().maxS;

        if (looksLikeBalls &&
            area >= Params().mergeLow * medArea && area <= Params().mergeHigh * medArea) {
            Rect roi = br;
            int m = (int)medR + 2;
            roi.x = max(0, roi.x - m);
           roi.y = max(0, roi.y - m);
            roi.width = min(mask.cols - roi.x, roi.width + 2 * m);
            roi.height = min(mask.rows - roi.y, roi.height + 2 * m);

            Mat blobMask = Mat::zeros(roi.size(), CV_8U);
            vector<Point> shifted;
            for (auto& p : c) shifted.push_back(Point(p.x - roi.x, p.y - roi.y));
            drawContours(blobMask, vector<vector<Point>>{shifted}, -1, Scalar(255), -1);

            Mat dist32;
             distanceTransform(blobMask, dist32, DIST_L2, 3);

            int k = max(5, (int)(medR * 0.6));
            if (k % 2 == 0) k++;
            Mat dil;
            dilate(dist32, dil, getStructuringElement(MORPH_ELLIPSE, Size(k, k)));

            Mat okDepth, okMax, peaks;
              inRange(dist32, Scalar(Params().peakMin * medR),
                            Scalar(Params().peakMax * medR), okDepth);
            compare(dist32, dil, okMax, CMP_EQ);
            bitwise_and(okDepth, okMax, peaks);
            peaks.convertTo(peaks, CV_8U);

            Mat ccLabels;
            int num = connectedComponents(peaks, ccLabels, 8, CV_32S);

            int found = 0;
            if (num - 1 >= 1) {
                Mat markers = Mat::zeros(roi.size(), CV_32S);
                markers.setTo(1, blobMask == 0);
                for (int i = 1; i < num; i++)
                    markers.setTo(i + 1, ccLabels == i);
                Mat srcRoi;
                src(roi).copyTo(srcRoi);
                watershed(srcRoi, markers);

                for (int i = 1; i < num; i++) {
                    Mat region;
                    compare(markers, i + 1, region, CMP_EQ);
                    int ra = countNonZero(region);
                 if (ra < Params().minFrag * medArea) continue;
                    double rEqR = sqrt(ra / CV_PI);
                    if (rEqR > Params().regionMax * medR) continue;

                    Scalar ms = mean(hsv(roi), region);
                    if (ms[1] > Params().maxS + 15) continue;

                    vector<Point> pts;
                   findNonZero(region, pts);
                  Point2f rc; float rad;
                    minEnclosingCircle(pts, rc, rad);
                    idx++;
                    total++;
                   found++;
                    circle(display, Point((int)(rc.x + roi.x), (int)(rc.y + roi.y)),
                           (int)rad, Scalar(0, 0, 255), 2, LINE_AA);
                    putText(display, to_string(idx),
                           Point((int)(rc.x + roi.x - rad),
                                  max(0, (int)(rc.y + roi.y - rad) - 4)),
                            FONT_HERSHEY_SIMPLEX, 0.55, Scalar(0, 0, 255), 2, LINE_AA);
                }
            }
            if (found == 0) {
                int n = (int)(area / medArea + 0.5);
                double medD = 2 * medR;
                int capX = max(1, (int)ceil(br.width / (medD * 0.9)));
                int capY = max(1, (int)ceil(br.height / (medD * 0.9)));
                if (n > capX * capY) n = capX * capY;
                if (n < 2) n = 2;
                if (n > Params().fallbackMax) n = Params().fallbackMax;
                int cols = max(1, (int)floor(br.width / medD));
                cols = min(cols, n);
             int rows = (n + cols - 1) / cols;
                total += n;
                for (int i = 0; i < n; i++) {
                    float cx = br.x + (i % cols + 0.5f) * (float)br.width / cols;
                   float cy = br.y + (i / cols + 0.5f) * (float)br.height / rows;
                    idx++;
                    circle(display, Point((int)cx, (int)cy), (int)medR,
                           Scalar(255, 0, 0), 2, LINE_AA);
                    putText(display, to_string(idx),
                            Point((int)(cx - medR), max(0, (int)(cy - medR) - 4)),
                         FONT_HERSHEY_SIMPLEX, 0.55, Scalar(255, 0, 0), 2, LINE_AA);
              }
             }
         }
    }

    putText(display, "Count: " + to_string(total),
            Point(10, 40), FONT_HERSHEY_SIMPLEX, 1.2,
            Scalar(0, 0, 255), 3, LINE_AA);
    imwrite(outPath, display);
    return total;
}
void batchDetect(const string& inDir, const string& outDir) {
    vector<string> exts = { ".jpg", ".jpeg", ".png", ".bmp",".JPG", ".PNG", ".JPEG", ".BMP" };
    vector<string> files;
    glob(inDir + "/*", files, false);
    sort(files.begin(), files.end());

    int total = 0;
    cout << "批处理目录: " << inDir << endl;
    for (auto& f : files) {
        bool isImg = false;
        for (auto& e : exts)
            if (f.size() >= e.size() && f.substr(f.size() - e.size()) == e)
                { isImg = true; break; }
        if (!isImg) continue;

        string name = f.substr(f.rfind('/') + 1);
        string outPath = outDir + "/" + name;
        int n = detectOne(f, outPath);
        if (n >= 0) {
            total += n;
            cout << "  " << name << "  ->  弹丸: " << n << endl;
        }
    }
    cout << "合计: " << total << endl;
    cout << "结果保存在: " << outDir << endl;
}
int main(int argc, char** argv) {
    if (argc < 2) {
        cerr << "用法:" << endl;
        cerr << "  单张:   " << argv[0] << " <图片路径> [输出路径]" << endl;
        cerr << "  批处理: " << argv[0] << " <图片目录> [输出目录]" << endl;
        return -1;
    }
    string in = argv[1];
    struct stat s;
    if (stat(in.c_str(), &s) == 0 && S_ISDIR(s.st_mode)) {
        string outDir = (argc >= 3) ? argv[2] : (in + "_result");
        mkdir(outDir.c_str(), 0777);
        batchDetect(in, outDir);
    } else {
        string out = (argc >= 3) ? argv[2] : "result.jpg";
        int n = detectOne(in, out);
        if (n >= 0) {
            cout << "检测到绿色弹丸数量: " << n << endl;
            cout << "结果已保存: " << out << endl;
        }
    }
    return 0;
}
