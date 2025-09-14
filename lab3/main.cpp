#include <opencv2/opencv.hpp>
#include <iostream>
#include <cmath>
#include <chrono>

using namespace std;

void computeOutputSize(const cv::Mat &src, double angle, cv::Size &size, cv::Point2f &offset) {
    double rad = angle * CV_PI / 180.0;
    double sinA = std::abs(std::sin(rad));
    double cosA = std::abs(std::cos(rad));
    int newWidth  = int(src.cols * cosA + src.rows * sinA);
    int newHeight = int(src.cols * sinA + src.rows * cosA);
    size = cv::Size(newWidth, newHeight);
    offset.x = (newWidth - src.cols) / 2.0;
    offset.y = (newHeight - src.rows) / 2.0;
}

cv::Mat rotateNearest(const cv::Mat &src, double angle) {
    cv::Size dstSize;
    cv::Point2f offset;
    computeOutputSize(src, angle, dstSize, offset);

    cv::Mat dst(dstSize, src.type(), cv::Scalar::all(0));
    double rad = angle * CV_PI / 180.0;
    double cosA = std::cos(rad);
    double sinA = std::sin(rad);

    cv::Point2f centerSrc(src.cols / 2.0f, src.rows / 2.0f);
    cv::Point2f centerDst(dst.cols / 2.0f, dst.rows / 2.0f);

    for (int y = 0; y < dst.rows; y++) {
        for (int x = 0; x < dst.cols; x++) {
            double xd = x - centerDst.x;
            double yd = y - centerDst.y;
            double xs = cosA * xd + sinA * yd + centerSrc.x;
            double ys = -sinA * xd + cosA * yd + centerSrc.y;
            int xsNearest = int(std::round(xs));
            int ysNearest = int(std::round(ys));
            if(xsNearest >= 0 && xsNearest < src.cols && ysNearest >= 0 && ysNearest < src.rows) {
                dst.at<cv::Vec3b>(y, x) = src.at<cv::Vec3b>(ysNearest, xsNearest);
            }
        }
    }
    return dst;
}

cv::Mat rotateBilinear(const cv::Mat &src, double angle) {
    cv::Size dstSize;
    cv::Point2f offset;
    computeOutputSize(src, angle, dstSize, offset);

    cv::Mat dst(dstSize, src.type(), cv::Scalar::all(0));
    double rad = angle * CV_PI / 180.0;
    double cosA = std::cos(rad);
    double sinA = std::sin(rad);

    cv::Point2f centerSrc(src.cols / 2.0f, src.rows / 2.0f);
    cv::Point2f centerDst(dst.cols / 2.0f, dst.rows / 2.0f);

    for (int y = 0; y < dst.rows; y++) {
        for (int x = 0; x < dst.cols; x++) {
            double xd = x - centerDst.x;
            double yd = y - centerDst.y;
            double xs = cosA * xd + sinA * yd + centerSrc.x;
            double ys = -sinA * xd + cosA * yd + centerSrc.y;

            int x0 = int(std::floor(xs));
            int y0 = int(std::floor(ys));
            double dx = xs - x0;
            double dy = ys - y0;

            cv::Vec3b value(0, 0, 0);
            for(int c = 0; c < 3; c++){
                double interp = 0.0;
                for (int m = 0; m <= 1; m++){
                    for (int n = 0; n <= 1; n++){
                        int xi = x0 + n;
                        int yi = y0 + m;
                        cv::Vec3b pixel = cv::Vec3b(0,0,0);
                        if(xi >= 0 && xi < src.cols && yi >= 0 && yi < src.rows)
                            pixel = src.at<cv::Vec3b>(yi, xi);
                        double weight = ((n==0)? (1-dx) : dx) * ((m==0)? (1-dy) : dy);
                        interp += pixel[c] * weight;
                    }
                }
                value[c] = cv::saturate_cast<uchar>(interp);
            }
            dst.at<cv::Vec3b>(y, x) = value;
        }
    }
    return dst;
}

double bicubicKernel(double x) {
    const double a = -0.5;
    x = std::abs(x);
    if(x <= 1)
        return (a + 2) * std::pow(x, 3) - (a + 3) * std::pow(x, 2) + 1;
    else if(x < 2)
        return a * std::pow(x, 3) - 5 * a * std::pow(x, 2) + 8 * a * x - 4 * a;
    else
        return 0;
}

cv::Mat rotateBicubic(const cv::Mat &src, double angle) {
    cv::Size dstSize;
    cv::Point2f offset;
    computeOutputSize(src, angle, dstSize, offset);

    cv::Mat dst(dstSize, src.type(), cv::Scalar::all(0));
    double rad = angle * CV_PI / 180.0;
    double cosA = std::cos(rad);
    double sinA = std::sin(rad);

    cv::Point2f centerSrc(src.cols / 2.0f, src.rows / 2.0f);
    cv::Point2f centerDst(dst.cols / 2.0f, dst.rows / 2.0f);

    for (int y = 0; y < dst.rows; y++) {
        for (int x = 0; x < dst.cols; x++) {
            double xd = x - centerDst.x;
            double yd = y - centerDst.y;
            double xs = cosA * xd + sinA * yd + centerSrc.x;
            double ys = -sinA * xd + cosA * yd + centerSrc.y;

            cv::Vec3b value(0, 0, 0);
            for (int c = 0; c < 3; c++){
                double interp = 0.0;
                double sumWeights = 0.0;
                int x_int = int(std::floor(xs));
                int y_int = int(std::floor(ys));
                for (int m = -1; m <= 2; m++){
                    for (int n = -1; n <= 2; n++){
                        int xi = x_int + n;
                        int yi = y_int + m;
                        double wx = bicubicKernel(xs - xi);
                        double wy = bicubicKernel(ys - yi);
                        double w = wx * wy;
                        uchar pixelVal = 0;
                        if(xi >= 0 && xi < src.cols && yi >= 0 && yi < src.rows)
                            pixelVal = src.at<cv::Vec3b>(yi, xi)[c];
                        interp += pixelVal * w;
                        sumWeights += w;
                    }
                }
                if (sumWeights != 0)
                    interp /= sumWeights;
                value[c] = cv::saturate_cast<uchar>(interp);
            }
            dst.at<cv::Vec3b>(y, x) = value;
        }
    }
    return dst;
}

cv::Mat createTestImage() {
    cv::Mat image(600, 800, CV_8UC3, cv::Scalar(255, 255, 255));

    for (int y = 0; y < image.rows; y++) {
        for (int x = 0; x < image.cols; x++) {
            float ratio = static_cast<float>(y) / image.rows;
            image.at<cv::Vec3b>(y, x) = cv::Vec3b(
                    255 * ratio,        // Красный канал
                    255 * ratio,        // Зеленый канал
                    255 * (1 - ratio)   // Синий канал
            );
        }
    }

    cv::rectangle(image, cv::Rect(50, 50, 200, 200), cv::Scalar(0, 0, 255), 5);
    cv::circle(image, cv::Point(600, 150), 80, cv::Scalar(0, 255, 0), cv::FILLED);
    cv::line(image, cv::Point(400, 50), cv::Point(750, 300), cv::Scalar(255, 0, 255), 3);

    for (int x = 0; x < image.cols; x += 10) {
        cv::line(image, cv::Point(x, 0), cv::Point(x, 599), cv::Scalar(200, 200, 200), 1);
    }
    for (int y = 0; y < image.rows; y += 10) {
        cv::line(image, cv::Point(0, y), cv::Point(799, y), cv::Scalar(200, 200, 200), 1);
    }

    for (int i = 0; i < image.rows; i += 20) {
        cv::line(image, cv::Point(0, i), cv::Point(i, 0), cv::Scalar(0, 0, 0), 1);
        cv::line(image, cv::Point(799, i), cv::Point(799-i, 0), cv::Scalar(0, 0, 0), 1);
    }

    std::vector<cv::Point> points = {
            cv::Point(10, 10), cv::Point(790, 10),
            cv::Point(10, 590), cv::Point(790, 590),
            cv::Point(400, 300)
    };
    for (const auto& p : points) {
        cv::circle(image, p, 5, cv::Scalar(0, 0, 0), cv::FILLED);
    }

    return image;
}

int main() {

    cv::Mat src = createTestImage();
    cv::imwrite("input_generated.png", src);

    double angle = 30.0;

    auto t1 = std::chrono::high_resolution_clock::now();
    cv::Mat resultNearest = rotateNearest(src, angle);
    auto t2 = std::chrono::high_resolution_clock::now();
    double timeNearest = std::chrono::duration<double, std::milli>(t2 - t1).count();

    t1 = std::chrono::high_resolution_clock::now();
    cv::Mat resultBilinear = rotateBilinear(src, angle);
    t2 = std::chrono::high_resolution_clock::now();
    double timeBilinear = std::chrono::duration<double, std::milli>(t2 - t1).count();

    t1 = std::chrono::high_resolution_clock::now();
    cv::Mat resultBicubic = rotateBicubic(src, angle);
    t2 = std::chrono::high_resolution_clock::now();
    double timeBicubic = std::chrono::duration<double, std::milli>(t2 - t1).count();

    std::cout << "Время работы методов (в мс):" << std::endl;
    std::cout << "Ближайший сосед: " << timeNearest << std::endl;
    std::cout << "Билинейная интерполяция: " << timeBilinear << std::endl;
    std::cout << "Бикубическая интерполяция: " << timeBicubic << std::endl;

    cv::imwrite("output_nearest.png", resultNearest);
    cv::imwrite("output_bilinear.png", resultBilinear);
    cv::imwrite("output_bicubic.png", resultBicubic);

    return 0;
}
