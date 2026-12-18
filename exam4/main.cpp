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
    int hMin = 22, sMin = 30, vMin = 42;
   int hMax = 95, sMax = 255, vMax = 255;
    int closeKernel = 7;
    int openKernel = 3;
    double minArea = 100;
   double minCirc = 0.60;
    double minFill = 0.50;
    double minConv = 0.82;
    double maxAspect = 1.5;
    double rLow = 0.45;
    double rHigh = 1.40;
    double mergeCircMin = 0.35;
   double mergeFill = 0.45;
    double mergeConv = 0.80;
    double maxAspectM = 3.0;
    double mergeLow = 1.5;
    double mergeHigh = 8.0;
   double peakDepthMin = 0.50;
    double peakDepthMax = 1.40;
    double peakSep = 0.70;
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
void drawBall(Mat& img, Point2f center, float radius, int index) {
    circle(img, center, (int)radius, Scalar(0, 0, 255), 2, LINE_AA);
    circle(img, center, 3, Scalar(0, 0, 255), -1, LINE_AA);
    putText(img, "#" + to_string(index),
            Point(center.x + (int)radius + 3, center.y + (int)radius + 3),
            FONT_HERSHEY_SIMPLEX, 0.45, Scalar(0, 0, 255), 1, LINE_AA);
}
int detectOne(const string& inPath, const string& outPath) {
    Mat src = imread(inPath, IMREAD_COLOR);
    if (src.empty()) { cerr << "  [跳过] 无法读取: " << inPath << endl; return -1; }
    Mat display = src.clone();
    
    Mat hsv, mask;
    cvtColor(src, hsv, COLOR_BGR2HSV);
    inRange(hsv, Scalar(Params().hMin, Params().sMin, Params().vMin),
                  Scalar(Params().hMax, Params().sMax, Params().vMax), mask);

    Mat kClose = getStructuringElement(MORPH_ELLIPSE,
                                       Size(Params().closeKernel, Params().closeKernel));
    Mat kOpen = getStructuringElement(MORPH_ELLIPSE,
                                      Size(Params().openKernel, Params().openKernel));
    morphologyEx(mask, mask, MORPH_CLOSE, kClose);
    morphologyEx(mask, mask, MORPH_OPEN, kOpen);

    vector<vector<Point>> contours;
    findContours(mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

    vector<double> cand;
    for (auto& c : contours) {
        double area = contourArea(c);
        if (area < Params().minArea) continue;
        double peri = arcLength(c, true);
        if (peri < 1e-3) continue;
        double circ = 4 * CV_PI * area / (peri * peri);
        if (circ < Params().minCirc) continue;
        Point2f cc; float rr;
        minEnclosingCircle(c, cc, rr);
        if (rr < 1) continue;
        if (area / (CV_PI * rr * rr) < Params().minFill) continue;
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

        if (circ >= Params().minCirc && fill >= Params().minFill &&
            conv >= Params().minConv && aspect <= Params().maxAspect &&
            rEq >= Params().rLow * medR && rEq <= Params().rHigh * medR &&
            greenCoverage(mask, cc, rr * 0.8f) >= 0.55) {
            idx++;
            drawBall(display, cc, rr, idx);
            total++;
        }
        else if (area >= Params().mergeLow * medArea &&
                 area <= Params().mergeHigh * medArea &&
                 circ >= Params().mergeCircMin && circ < Params().minCirc &&
                 fill >= Params().mergeFill && conv >= Params().mergeConv &&
                 aspect <= Params().maxAspectM) {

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

            Mat dil;
            dilate(dist32, dil, getStructuringElement(MORPH_RECT, Size(5, 5)));
            Mat okDepth, okMax, peaks;
            inRange(dist32, Scalar(Params().peakDepthMin * medR),
                            Scalar(Params().peakDepthMax * medR), okDepth);
            compare(dist32, dil, okMax, CMP_EQ);
            bitwise_and(okDepth, okMax, peaks);
            peaks.convertTo(peaks, CV_8U);

            vector<vector<Point>> pblobs;
            findContours(peaks, pblobs, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
            int found = 0;
            vector<Point2f> pcList;
            for (auto& pb : pblobs) {
                Moments mm = moments(pb);
                if (mm.m00 == 0) continue;
                Point2f pc((float)(mm.m10 / mm.m00) + roi.x,
                           (float)(mm.m01 / mm.m00) + roi.y);

                bool dup = false;
                for (auto& q : pcList)
                    if (norm(pc - q) < Params().peakSep * medR) { dup = true; break; }
               if (dup) continue;

                float depth = dist32.at<float>(
                (int)(mm.m01 / mm.m00), (int)(mm.m10 / mm.m00));
                float r = depth * 1.05f;
                r = max((float)(medR * 0.5f), min(r, (float)(medR * 1.3f)));

                if (greenCoverage(mask, pc, r * 0.85f) < 0.40) continue;
              pcList.push_back(pc);
                idx++;
                drawBall(display, pc, r, idx);
                found++;
            }
              if (found == 0) {
                int n = (int)(area / medArea + 0.5);
                if (n < 2) n = 2;
                if (n > 8) n = 8;
                drawBall(display, cc, (float)sqrt(area / CV_PI), idx + 1);
                idx++;
                putText(display, "x" + to_string(n),
                        Point((int)(cc.x + rr), (int)(cc.y + rr)),
                        FONT_HERSHEY_SIMPLEX, 0.55, Scalar(0, 0, 255), 2, LINE_AA);
                total += n;
            } else {
                total += found;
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
    vector<string> exts = { ".jpg", ".jpeg", ".png", ".bmp",
                            ".JPG", ".PNG", ".JPEG", ".BMP" };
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
