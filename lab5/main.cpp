#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cmath>
#include <random>

using namespace cv;
using namespace std;

double calculateImagePSNR(const Mat& referenceImage, const Mat& processedImage) {
    double sumSquaredErrors = 0;
    for (int row = 0; row < referenceImage.rows; row++) {
        for (int col = 0; col < referenceImage.cols; col++) {
            int pixelDifference = referenceImage.at<uchar>(row, col) -
                                  processedImage.at<uchar>(row, col);
            sumSquaredErrors += pixelDifference * pixelDifference;
        }
    }
    if (sumSquaredErrors <= 1e-10) return INFINITY;
    double meanSquaredError = sumSquaredErrors / (referenceImage.rows * referenceImage.cols);
    return 10.0 * log10(255.0 * 255.0 / meanSquaredError);
}

void addSaltAndPepperNoise(const Mat& sourceImage, Mat& noisyImage, double impulseNoiseDensity) {
    noisyImage = sourceImage.clone();
    int totalPixels = sourceImage.rows * sourceImage.cols;
    int noisePixelsCount = static_cast<int>(totalPixels * impulseNoiseDensity);

    for (int count = 0; count < noisePixelsCount; count++) {
        int randomRow = rand() % sourceImage.rows;
        int randomCol = rand() % sourceImage.cols;
        noisyImage.at<uchar>(randomRow, randomCol) = (rand() % 2) * 255;
    }
}

void addGaussianNoise(const Mat& sourceImage, Mat& noisyImage, double noiseMean, double noiseStdDev) {
    noisyImage = sourceImage.clone();
    default_random_engine randomGenerator;
    normal_distribution<double> noiseDistribution(noiseMean, noiseStdDev);

    for (int row = 0; row < sourceImage.rows; row++) {
        for (int col = 0; col < sourceImage.cols; col++) {
            double noiseValue = noiseDistribution(randomGenerator);
            int pixelValue = noisyImage.at<uchar>(row, col) + noiseValue;
            noisyImage.at<uchar>(row, col) = saturate_cast<uchar>(pixelValue);
        }
    }
}

Mat applyRankOrderFilter(const Mat& sourceImage, int kernelSize, double rankPosition) {
    Mat filteredImage = sourceImage.clone();
    int kernelRadius = kernelSize / 2;
    vector<uchar> window(kernelSize * kernelSize);

    for (int row = kernelRadius; row < sourceImage.rows - kernelRadius; row++) {
        for (int col = kernelRadius; col < sourceImage.cols - kernelRadius; col++) {
            int k = 0;
            for (int dy = -kernelRadius; dy <= kernelRadius; dy++) {
                for (int dx = -kernelRadius; dx <= kernelRadius; dx++) {
                    window[k++] = sourceImage.at<uchar>(row + dy, col + dx);
                }
            }
            int rankIndex = static_cast<int>(rankPosition * (window.size() - 1));
            nth_element(window.begin(), window.begin() + rankIndex, window.end());
            filteredImage.at<uchar>(row, col) = window[rankIndex];
        }
    }
    return filteredImage;
}

Mat applyTruncatedMeanFilter(const Mat& sourceImage, int kernelSize, int truncationCount) {
    Mat filteredImage = sourceImage.clone();
    int kernelRadius = kernelSize / 2;
    vector<uchar> sortingWindow(kernelSize * kernelSize);

    for (int row = kernelRadius; row < sourceImage.rows - kernelRadius; row++) {
        for (int col = kernelRadius; col < sourceImage.cols - kernelRadius; col++) {
            int windowIndex = 0;
            for (int kernelRow = -kernelRadius; kernelRow <= kernelRadius; kernelRow++) {
                for (int kernelCol = -kernelRadius; kernelCol <= kernelRadius; kernelCol++) {
                    sortingWindow[windowIndex++] = sourceImage.at<uchar>(row + kernelRow, col + kernelCol);
                }
            }
            sort(sortingWindow.begin(), sortingWindow.end());

            int sum = 0;
            int validPixelsCount = sortingWindow.size() - 2 * truncationCount;
            for (int index = truncationCount; index < sortingWindow.size() - truncationCount; index++) {
                sum += sortingWindow[index];
            }
            filteredImage.at<uchar>(row, col) = sum / validPixelsCount;
        }
    }
    return filteredImage;
}

Mat applyMeanFilter(const Mat& sourceImage, int kernelSize) {
    Mat filteredImage = sourceImage.clone();
    int kernelRadius = kernelSize / 2;
    int kernelArea = kernelSize * kernelSize;

    for (int row = kernelRadius; row < sourceImage.rows - kernelRadius; row++) {
        for (int col = kernelRadius; col < sourceImage.cols - kernelRadius; col++) {
            int sum = 0;
            for (int kernelRow = -kernelRadius; kernelRow <= kernelRadius; kernelRow++) {
                for (int kernelCol = -kernelRadius; kernelCol <= kernelRadius; kernelCol++) {
                    sum += sourceImage.at<uchar>(row + kernelRow, col + kernelCol);
                }
            }
            filteredImage.at<uchar>(row, col) = sum / kernelArea;
        }
    }
    return filteredImage;
}

Mat applyMedianFilter(const Mat& sourceImage, int kernelSize) {
    Mat filteredImage = sourceImage.clone();
    int kernelRadius = kernelSize / 2;
    vector<uchar> window(kernelSize * kernelSize);

    for (int row = kernelRadius; row < sourceImage.rows - kernelRadius; row++) {
        for (int col = kernelRadius; col < sourceImage.cols - kernelRadius; col++) {
            int k = 0;
            for (int dy = -kernelRadius; dy <= kernelRadius; dy++) {
                for (int dx = -kernelRadius; dx <= kernelRadius; dx++) {
                    window[k++] = sourceImage.at<uchar>(row + dy, col + dx);
                }
            }
            nth_element(window.begin(), window.begin() + window.size() / 2, window.end());
            filteredImage.at<uchar>(row, col) = window[window.size() / 2];
        }
    }
    return filteredImage;
}


Mat performErosion(const Mat& sourceImage, int kernelSize) {
    Mat erodedImage = sourceImage.clone();
    int kernelRadius = kernelSize / 2;

    for (int row = kernelRadius; row < sourceImage.rows - kernelRadius; row++) {
        for (int col = kernelRadius; col < sourceImage.cols - kernelRadius; col++) {
            uchar minIntensity = 255;
            for (int kernelRow = -kernelRadius; kernelRow <= kernelRadius; kernelRow++) {
                for (int kernelCol = -kernelRadius; kernelCol <= kernelRadius; kernelCol++) {
                    uchar pixelValue = sourceImage.at<uchar>(row + kernelRow, col + kernelCol);
                    if (pixelValue < minIntensity) minIntensity = pixelValue;
                }
            }
            erodedImage.at<uchar>(row, col) = minIntensity;
        }
    }
    return erodedImage;
}

Mat performDilation(const Mat& sourceImage, int kernelSize) {
    Mat dilatedImage = sourceImage.clone();
    int kernelRadius = kernelSize / 2;

    for (int row = kernelRadius; row < sourceImage.rows - kernelRadius; row++) {
        for (int col = kernelRadius; col < sourceImage.cols - kernelRadius; col++) {
            uchar maxIntensity = 0;
            for (int kernelRow = -kernelRadius; kernelRow <= kernelRadius; kernelRow++) {
                for (int kernelCol = -kernelRadius; kernelCol <= kernelRadius; kernelCol++) {
                    uchar pixelValue = sourceImage.at<uchar>(row + kernelRow, col + kernelCol);
                    if (pixelValue > maxIntensity) maxIntensity = pixelValue;
                }
            }
            dilatedImage.at<uchar>(row, col) = maxIntensity;
        }
    }
    return dilatedImage;
}

Mat performOpening(const Mat& sourceImage, int kernelSize) {
    Mat erodedImage = performErosion(sourceImage, kernelSize);
    return performDilation(erodedImage, kernelSize);
}

Mat performClosing(const Mat& sourceImage, int kernelSize) {
    Mat dilatedImage = performDilation(sourceImage, kernelSize);
    return performErosion(dilatedImage, kernelSize);
}

int main() {
    Mat sourceImage = imread("test.png", IMREAD_GRAYSCALE);

    Mat saltPepperNoiseImage, gaussianNoiseImage;
    addSaltAndPepperNoise(sourceImage, saltPepperNoiseImage, 0.05);
    addGaussianNoise(sourceImage, gaussianNoiseImage, 0, 20);

    const int filterKernelSize = 3;
    const int truncationLimit = 1;
    const double rankParameter = 0.5;

    Mat impulseMeanFiltered = applyMeanFilter(saltPepperNoiseImage, filterKernelSize);
    Mat impulseMedianFiltered = applyMedianFilter(saltPepperNoiseImage, filterKernelSize);
    Mat impulseTruncatedFiltered = applyTruncatedMeanFilter(saltPepperNoiseImage, filterKernelSize, truncationLimit);
    Mat impulseRankFiltered = applyRankOrderFilter(saltPepperNoiseImage, filterKernelSize, rankParameter);

    Mat gaussianMeanFiltered = applyMeanFilter(gaussianNoiseImage, filterKernelSize);
    Mat gaussianMedianFiltered = applyMedianFilter(gaussianNoiseImage, filterKernelSize);
    Mat gaussianTruncatedFiltered = applyTruncatedMeanFilter(gaussianNoiseImage, filterKernelSize, truncationLimit);
    Mat gaussianRankFiltered = applyRankOrderFilter(gaussianNoiseImage, filterKernelSize, rankParameter);

    cout << "PSNR для импульсного шума:\n";
    cout << "Среднее: " << calculateImagePSNR(sourceImage, impulseMeanFiltered) << " dB\n";
    cout << "Медианный: " << calculateImagePSNR(sourceImage, impulseMedianFiltered) << " dB\n";
    cout << "Усечённое среднее: " << calculateImagePSNR(sourceImage, impulseTruncatedFiltered) << " dB\n";
    cout << "Ранговый: " << calculateImagePSNR(sourceImage, impulseRankFiltered) << " dB\n\n";

    cout << "PSNR для гауссовского шума:\n";
    cout << "Среднее: " << calculateImagePSNR(sourceImage, gaussianMeanFiltered) << " dB\n";
    cout << "Медианный: " << calculateImagePSNR(sourceImage, gaussianMedianFiltered) << " dB\n";
    cout << "Усечённое среднее: " << calculateImagePSNR(sourceImage, gaussianTruncatedFiltered) << " dB\n";
    cout << "Ранговый: " << calculateImagePSNR(sourceImage, gaussianRankFiltered) << " dB\n";

    const int morphologyKernelSize = 3;
    Mat erodedImage = performErosion(sourceImage, morphologyKernelSize);
    Mat dilatedImage = performDilation(sourceImage, morphologyKernelSize);
    Mat openedImage = performOpening(sourceImage, morphologyKernelSize);
    Mat closedImage = performClosing(sourceImage, morphologyKernelSize);

    imwrite("original.png", sourceImage);
    imwrite("salt_pepper_noise.png", saltPepperNoiseImage);
    imwrite("gaussian_noise.png", gaussianNoiseImage);
    imwrite("impulse_mean_filtered.png", impulseMeanFiltered);
    imwrite("impulse_median_filtered.png", impulseMedianFiltered);
    imwrite("impulse_truncated_filtered.png", impulseTruncatedFiltered);
    imwrite("impulse_rank_filtered.png", impulseRankFiltered);
    imwrite("gaussian_mean_filtered.png", gaussianMeanFiltered);
    imwrite("gaussian_median_filtered.png", gaussianMedianFiltered);
    imwrite("gaussian_truncated_filtered.png", gaussianTruncatedFiltered);
    imwrite("gaussian_rank_filtered.png", gaussianRankFiltered);
    imwrite("eroded.png", erodedImage);
    imwrite("dilated.png", dilatedImage);
    imwrite("opened.png", openedImage);
    imwrite("closed.png", closedImage);

    return 0;
}