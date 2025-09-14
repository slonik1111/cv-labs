#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <queue>
#include <cmath>
#include <map>

using namespace cv;
using namespace std;

struct Region {
    int id;
    vector<Point> pixels;
    int area;
    int perimeter;
    double moment10;
    double moment01;
    double centralMoment20;
    double centralMoment02;
    double centroidX;
    double centroidY;
};

Mat generate_test_image(int width = 400, int height = 400) {
    Mat gray_image(height, width, CV_8UC1, Scalar(50));
    RNG rng(12345);

    circle(gray_image, Point(100, 100), 15, Scalar(200), FILLED);
    circle(gray_image, Point(200, 200), 25, Scalar(200), FILLED);
    circle(gray_image, Point(300, 300), 40, Scalar(200), FILLED);

    rectangle(gray_image, Rect(50, 300, 30, 30), Scalar(200), FILLED);
    rectangle(gray_image, Rect(300, 50, 50, 50), Scalar(200), FILLED);

    // Добавляем шум
    for (int y = 0; y < gray_image.rows; ++y) {
        for (int x = 0; x < gray_image.cols; ++x) {
            if (rng.uniform(0, 100) < 3) {
                gray_image.at<uchar>(y, x) = rng.uniform(0, 50);
            }
        }
    }
    return gray_image;
}

int compute_otsu_threshold(const Mat& gray_image) {
    vector<int> histogram(256, 0);
    for (int y = 0; y < gray_image.rows; ++y) {
        for (int x = 0; x < gray_image.cols; ++x) {
            histogram[gray_image.at<uchar>(y, x)]++;
        }
    }

    int total_pixels = gray_image.rows * gray_image.cols;
    double sum_all = 0;
    for (int t = 0; t < 256; ++t) {
        sum_all += t * histogram[t];
    }

    double sum_background = 0.0;
    int weight_background = 0;
    int weight_foreground = 0;
    double max_between_var = 0.0;
    int best_threshold = 0;

    for (int t = 0; t < 256; ++t) {
        weight_background += histogram[t];
        if (weight_background == 0) continue;
        weight_foreground = total_pixels - weight_background;
        if (weight_foreground == 0) break;

        sum_background += t * histogram[t];
        double mean_background = sum_background / weight_background;
        double mean_foreground = (sum_all - sum_background) / weight_foreground;
        double between_var = weight_background * weight_foreground *
                             (mean_background - mean_foreground) *
                             (mean_background - mean_foreground);

        if (between_var > max_between_var) {
            max_between_var = between_var;
            best_threshold = t;
        }
    }
    return best_threshold;
}

Mat binarize_image(const Mat& gray_image, int threshold_value) {
    Mat binary_image(gray_image.size(), CV_8UC1);
    for (int y = 0; y < gray_image.rows; ++y) {
        for (int x = 0; x < gray_image.cols; ++x) {
            binary_image.at<uchar>(y, x) =
                    (gray_image.at<uchar>(y, x) > threshold_value) ? 255 : 0;
        }
    }
    return binary_image;
}

int label_component_bfs(const Mat& binary_image,
                        Mat& label_map,
                        int start_x,
                        int start_y,
                        int region_id,
                        Region& region) {
    static const int dx[4] = { -1, 1, 0, 0 };
    static const int dy[4] = { 0, 0, -1, 1 };
    queue<Point> pixel_queue;
    pixel_queue.push(Point(start_x, start_y));
    label_map.at<int>(start_y, start_x) = region_id;
    region.id = region_id;

    int width = binary_image.cols;
    int height = binary_image.rows;

    region.area = 0;
    region.perimeter = 0;
    region.moment10 = 0.0;
    region.moment01 = 0.0;
    region.centralMoment20 = 0.0;
    region.centralMoment02 = 0.0;

    while (!pixel_queue.empty()) {
        Point p = pixel_queue.front();
        pixel_queue.pop();

        region.pixels.push_back(p);
        region.area++;
        region.moment10 += p.x;
        region.moment01 += p.y;

        int local_edge_count = 0;
        for (int i = 0; i < 4; ++i) {
            int nx = p.x + dx[i];
            int ny = p.y + dy[i];
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                if (binary_image.at<uchar>(ny, nx) == 255 &&
                    label_map.at<int>(ny, nx) == 0) {
                    label_map.at<int>(ny, nx) = region_id;
                    pixel_queue.push(Point(nx, ny));
                }
                if (binary_image.at<uchar>(ny, nx) == 0) {
                    local_edge_count++;
                }
            } else {
                local_edge_count++;
            }
        }
        region.perimeter += local_edge_count;
    }

    // Вычисление центроида и центральных моментов
    region.centroidX = region.moment10 / region.area;
    region.centroidY = region.moment01 / region.area;
    for (const auto& p : region.pixels) {
        double dx_val = p.x - region.centroidX;
        double dy_val = p.y - region.centroidY;
        region.centralMoment20 += dx_val * dx_val;
        region.centralMoment02 += dy_val * dy_val;
    }
    return region.area;
}

bool is_circle_like(const Region& region, double tolerance = 0.05) {
    if (region.area <= 30) return false;
    double kl2 = 2.0 * M_PI *
                 (region.centralMoment20 + region.centralMoment02) /
                 (region.area * region.area);
    return fabs(kl2 - 1.0) < tolerance;
}

int main() {
    Mat original_image = generate_test_image();
    imwrite("original_image.png", original_image);

    int otsu_value = compute_otsu_threshold(original_image);
    cout << "Otsu threshold: " << otsu_value << endl;
    Mat binary_image = binarize_image(original_image, otsu_value);
    imwrite("thresholded_image.png", binary_image);

    Mat label_map = Mat::zeros(binary_image.size(), CV_32SC1);
    vector<Region> regions;
    int next_region_id = 1;

    for (int y = 0; y < binary_image.rows; ++y) {
        for (int x = 0; x < binary_image.cols; ++x) {
            if (binary_image.at<uchar>(y, x) == 255 &&
                label_map.at<int>(y, x) == 0) {
                Region region;
                label_component_bfs(binary_image, label_map, x, y,
                                    next_region_id, region);
                regions.push_back(region);
                next_region_id++;
            }
        }
    }
    cout << "Total regions found: " << regions.size() << "\n";

    Mat labeled_map = Mat::zeros(label_map.size(), CV_8UC3);
    map<int, Vec3b> color_palette;
    RNG rng(12345);

    for (int y = 0; y < label_map.rows; ++y) {
        for (int x = 0; x < label_map.cols; ++x) {
            int lbl = label_map.at<int>(y, x);
            if (lbl > 0) {
                if (!color_palette.count(lbl)) {
                    color_palette[lbl] = Vec3b(rng.uniform(0, 256),
                                               rng.uniform(0, 256),
                                               rng.uniform(0, 256));
                }
                labeled_map.at<Vec3b>(y, x) = color_palette[lbl];
            }
        }
    }
    imwrite("labeled_regions.png", labeled_map);

    Mat circle_mask = Mat::zeros(original_image.size(), CV_8UC1);
    int circle_count = 0;

    for (const auto& region : regions) {
        if (is_circle_like(region)) {
            circle_count++;
            for (const auto& p : region.pixels) {
                circle_mask.at<uchar>(p.y, p.x) = 255;
            }
        }
    }
    cout << "Circle-like regions detected: " << circle_count << endl;
    imwrite("circle_regions.png", circle_mask);

    return 0;
}
