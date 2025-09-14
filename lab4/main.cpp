#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>

using namespace cv;
using namespace std;

// 2D пространственная свертка с произвольным ядром
Mat perform2DConvolution(const Mat &inputImage, const Mat &convKernel, bool normalizeResult = true) {
    Mat inputFloat;
    inputImage.convertTo(inputFloat, CV_32F);

    Mat outputImage = Mat::zeros(inputImage.size(), CV_32F);

    const int kernelRows = convKernel.rows;
    const int kernelCols = convKernel.cols;
    const int kernelCenterX = kernelCols / 2;
    const int kernelCenterY = kernelRows / 2;

    Mat paddedInput;
    copyMakeBorder(inputFloat, paddedInput, kernelCenterY, kernelCenterY,
                   kernelCenterX, kernelCenterX, BORDER_REPLICATE);

    for (int row = 0; row < inputImage.rows; row++) {
        for (int col = 0; col < inputImage.cols; col++) {
            float convSum = 0.0f;
            for (int kernelRow = 0; kernelRow < kernelRows; kernelRow++) {
                for (int kernelCol = 0; kernelCol < kernelCols; kernelCol++) {
                    const int yPos = row + kernelRow;
                    const int xPos = col + kernelCol;
                    convSum += paddedInput.at<float>(yPos, xPos) * convKernel.at<float>(kernelRow, kernelCol);
                }
            }
            outputImage.at<float>(row, col) = convSum;
        }
    }

    if (normalizeResult) {
        Mat normalizedResult;
        normalize(outputImage, normalizedResult, 0, 255, NORM_MINMAX);
        normalizedResult.convertTo(normalizedResult, CV_8U);
        return normalizedResult;
    }
    return outputImage;
}

// Генератор Гауссова шума
Mat addGaussianNoise(const Mat &originalImage, double noiseMean = 0.0, double noiseStdDev = 20.0) {
    Mat noiseComponent(originalImage.size(), CV_16SC1);
    randn(noiseComponent, noiseMean, noiseStdDev);

    Mat convertedImage;
    originalImage.convertTo(convertedImage, CV_16SC1);

    Mat noisyImage;
    addWeighted(convertedImage, 1.0, noiseComponent, 1.0, 0.0, convertedImage);
    convertedImage.convertTo(noisyImage, originalImage.type());
    return noisyImage;
}

// Генератор импульсного шума (соль-перец)
Mat addSaltAndPepperNoise(const Mat &originalImage, double noiseDensity = 0.05) {
    Mat noisyImage = originalImage.clone();
    const int noisePixels = static_cast<int>(noiseDensity * originalImage.total());

    for (int n = 0; n < noisePixels; n++) {
        const int randomRow = rand() % noisyImage.rows;
        const int randomCol = rand() % noisyImage.cols;
        noisyImage.at<uchar>(randomRow, randomCol) = (rand() % 2) ? 255 : 0;
    }
    return noisyImage;
}

// Низкочастотный фильтр (усредняющий)
Mat applyBoxBlur(const Mat &inputImage) {
    Mat boxKernel = (Mat_<float>(3,3) <<
                                      1, 1, 1,
            1, 1, 1,
            1, 1, 1);
    boxKernel /= 9.0f;
    return perform2DConvolution(inputImage, boxKernel);
}

// Адаптивный усредняющий фильтр с пороговой обработкой
Mat applyAdaptiveMeanFilter(const Mat &inputImage, int filterSize = 3, int differenceThreshold = 20) {
    const int padding = filterSize / 2;
    Mat filteredImage = inputImage.clone();

    for (int row = 0; row < inputImage.rows; row++) {
        for (int col = 0; col < inputImage.cols; col++) {
            int pixelSum = 0;
            int pixelCount = 0;

            // Обход окрестности
            for (int dy = -padding; dy <= padding; dy++) {
                for (int dx = -padding; dx <= padding; dx++) {
                    const int neighborRow = row + dy;
                    const int neighborCol = col + dx;

                    if (neighborRow >= 0 && neighborRow < inputImage.rows &&
                        neighborCol >= 0 && neighborCol < inputImage.cols)
                    {
                        pixelSum += inputImage.at<uchar>(neighborRow, neighborCol);
                        pixelCount++;
                    }
                }
            }

            const int localMean = pixelSum / pixelCount;
            if (abs(inputImage.at<uchar>(row, col) - localMean) > differenceThreshold) {
                filteredImage.at<uchar>(row, col) = localMean;
            }
        }
    }
    return filteredImage;
}

Mat detectZeroCrossings(const Mat &filterResponse, int edgeThreshold = 10, float minMagnitude = 15.0f) {
    Mat edgeMap = Mat::zeros(filterResponse.size(), CV_8U);

    for (int row = 1; row < filterResponse.rows - 1; row++) {
        for (int col = 1; col < filterResponse.cols - 1; col++) {
            const float currentValue = filterResponse.at<float>(row, col);

            // Пропускаем слабые границы (низкая "энергия" отклика)
            if (abs(currentValue) < minMagnitude)
                continue;

            bool isEdge = false;

            // Все 8 соседей
            const vector<Point> neighbors = {
                    {row-1, col-1}, {row-1, col}, {row-1, col+1},
                    {row, col-1},                 {row, col+1},
                    {row+1, col-1}, {row+1, col}, {row+1, col+1}
            };

            for (const Point &p : neighbors) {
                const float neighborValue = filterResponse.at<float>(p);

                // Zero-crossing с достаточной разностью
                if ((currentValue * neighborValue < 0) &&
                    (abs(currentValue - neighborValue) > edgeThreshold)) {
                    isEdge = true;
                    break;
                }
            }

            if (isEdge)
                edgeMap.at<uchar>(row, col) = 255;
        }
    }

    return edgeMap;
}


Mat computeLaplacian(const Mat &inputImage) {
    Mat laplacianKernel = (Mat_<float>(3,3) <<
                                            1,  1, 1,
            1, -8, 1,
            1,  1, 1);
    return perform2DConvolution(inputImage, laplacianKernel, false);
}

Mat computeLaplacianOfGaussian(const Mat &inputImage, int gaussianSize = 5, double sigma = 1.0) {
    const int radius = gaussianSize / 2;
    Mat gaussKernel(gaussianSize, gaussianSize, CV_32F);
    float sumWeights = 0.0f;

    for (int y = -radius; y <= radius; y++) {
        for (int x = -radius; x <= radius; x++) {
            const float weight = exp(-(x*x + y*y)/(2*sigma*sigma));
            gaussKernel.at<float>(y+radius, x+radius) = weight;
            sumWeights += weight;
        }
    }
    gaussKernel /= sumWeights;

    Mat blurredImage = perform2DConvolution(inputImage, gaussKernel, false);

    return computeLaplacian(blurredImage);
}

Mat sharpenImage(const Mat &inputImage, double sharpnessFactor = 1.5) {
    Mat blurred;
    GaussianBlur(inputImage, blurred, Size(3,3), 0);

    Mat sharpened;
    addWeighted(inputImage, 1 + sharpnessFactor, blurred, -sharpnessFactor, 0, sharpened);
    return sharpened;
}

int main() {
    Mat sourceImage = imread("test.png", IMREAD_GRAYSCALE);

    Mat boxBlurred = applyBoxBlur(sourceImage);
    imwrite("box_blur.png", boxBlurred);

    Mat gaussianNoiseImage = addGaussianNoise(sourceImage);
    imwrite("gaussian_noise.png", gaussianNoiseImage);
    Mat denoisedGaussian = applyBoxBlur(gaussianNoiseImage);
    imwrite("denoised_gaussian.png", denoisedGaussian);

    Mat saltPepperNoiseImage = addSaltAndPepperNoise(sourceImage);
    imwrite("salt_pepper_noise.png", saltPepperNoiseImage);
    Mat denoisedImpulse = applyBoxBlur(saltPepperNoiseImage);
    imwrite("denoised_impulse.png", denoisedImpulse);

    Mat adaptiveFiltered = applyAdaptiveMeanFilter(sourceImage);
    imwrite("adaptive_mean_filter.png", adaptiveFiltered);

    Mat laplacianResult = computeLaplacian(sourceImage);
    Mat laplacianVisual;
    normalize(laplacianResult, laplacianVisual, 0, 255, NORM_MINMAX, CV_8U);
    imwrite("laplacian.png", laplacianVisual);
    Mat laplacianEdges = detectZeroCrossings(laplacianResult, 10, 20.0f);
    imwrite("laplacian_edges.png", laplacianEdges);

    Mat logResult = computeLaplacianOfGaussian(sourceImage);
    Mat logVisual;
    normalize(logResult, logVisual, 0, 255, NORM_MINMAX, CV_8U);
    imwrite("log.png", logVisual);
    Mat logEdges = detectZeroCrossings(logResult, 10, 20.0f);
    imwrite("log_edges.png", logEdges);

    Mat sharpenedImage = sharpenImage(sourceImage);
    imwrite("sharpened.png", sharpenedImage);

    cout << "Все операции успешно завершены!" << endl;
    return 0;
}