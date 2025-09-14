#include <opencv2/opencv.hpp>
#include <iostream>
#include <limits>
#include <tiffio.h>

using namespace cv;
using namespace std;

uint16_t readUInt16(std::ifstream& in, bool littleEndian) {
    uint8_t b1, b2;
    in.read(reinterpret_cast<char*>(&b1), 1);
    in.read(reinterpret_cast<char*>(&b2), 1);
    if (littleEndian) {
        return static_cast<uint16_t>(b1) | (static_cast<uint16_t>(b2) << 8);
    } else {
        return static_cast<uint16_t>(b2) | (static_cast<uint16_t>(b1) << 8);
    }
}

uint32_t readUInt32(std::ifstream& in, bool littleEndian) {
    uint8_t b[4];
    in.read(reinterpret_cast<char*>(b), 4);
    if (littleEndian) {
        return static_cast<uint32_t>(b[0]) |
               (static_cast<uint32_t>(b[1]) << 8) |
               (static_cast<uint32_t>(b[2]) << 16) |
               (static_cast<uint32_t>(b[3]) << 24);
    } else {
        return static_cast<uint32_t>(b[3]) |
               (static_cast<uint32_t>(b[2]) << 8) |
               (static_cast<uint32_t>(b[1]) << 16) |
               (static_cast<uint32_t>(b[0]) << 24);
    }
}

bool readTIFFColor(const std::string& filename, cv::Mat& out) {
    std::ifstream in(filename, std::ios::binary);
    if (!in.is_open()) {
        std::cerr << "Ошибка: не удалось открыть файл: " << filename << std::endl;
        return false;
    }

    char byteOrderChars[2];
    in.read(byteOrderChars, 2);
    bool littleEndian = (byteOrderChars[0] == 'I' && byteOrderChars[1] == 'I');

    if (!littleEndian && !(byteOrderChars[0] == 'M' && byteOrderChars[1] == 'M')) {
        std::cerr << "Ошибка: неизвестный порядок байт" << std::endl;
        return false;
    }

    uint16_t magic = readUInt16(in, littleEndian);
    if (magic != 42) {
        std::cerr << "Ошибка: неверное TIFF-магическое значение: " << magic << std::endl;
        return false;
    }

    uint32_t ifdOffset = readUInt32(in, littleEndian);
    in.seekg(ifdOffset, std::ios::beg);
    uint16_t numEntries = readUInt16(in, littleEndian);

    uint32_t imageWidth = 0, imageHeight = 0;
    uint16_t bitsPerSample[3] = {0};
    uint32_t bitsPerSampleOffset = 0;
    uint16_t samplesPerPixel = 1, compression = 1;
    uint32_t rowsPerStrip = 0;
    uint32_t stripOffsetsOffset = 0, stripByteCountsOffset = 0, stripCount = 0;
    std::vector<uint32_t> stripOffsets, stripByteCounts;

    for (int i = 0; i < numEntries; ++i) {
        uint16_t tag = readUInt16(in, littleEndian);
        uint16_t type = readUInt16(in, littleEndian);
        uint32_t count = readUInt32(in, littleEndian);
        uint32_t valueOrOffset = readUInt32(in, littleEndian);

        switch (tag) {
            case 256: imageWidth = valueOrOffset; break;
            case 257: imageHeight = valueOrOffset; break;
            case 258: // BitsPerSample
                if (count == 1) {
                    bitsPerSample[0] = static_cast<uint16_t>(valueOrOffset & 0xFFFF);
                } else if (count == 3) {
                    bitsPerSampleOffset = valueOrOffset;
                }
                break;
            case 259: compression = valueOrOffset & 0xFFFF; break;
            case 273:
                if (count == 1) {
                    stripOffsets.push_back(valueOrOffset);
                } else {
                    stripOffsetsOffset = valueOrOffset;
                    stripCount = count;
                }
                break;
            case 279:
                if (count == 1) {
                    stripByteCounts.push_back(valueOrOffset);
                } else {
                    stripByteCountsOffset = valueOrOffset;
                }
                break;
            case 277: samplesPerPixel = valueOrOffset & 0xFFFF; break;
            case 278: rowsPerStrip = valueOrOffset; break;
        }
    }

    if (samplesPerPixel != 3) {
        std::cerr << "Ошибка: поддерживаются только RGB изображения" << std::endl;
        return false;
    }

    if (bitsPerSampleOffset > 0) {
        in.seekg(bitsPerSampleOffset, std::ios::beg);
        for (int i = 0; i < 3; ++i) {
            bitsPerSample[i] = readUInt16(in, littleEndian);
        }
    }

    if (bitsPerSample[0] != 8 || bitsPerSample[1] != 8 || bitsPerSample[2] != 8) {
        std::cerr << "Ошибка: поддерживаются только 8-битные каналы RGB" << std::endl;
        return false;
    }

    if (compression != 1) {
        std::cerr << "Ошибка: поддерживаются только несжатые изображения" << std::endl;
        return false;
    }

    if (stripCount > 0) {
        in.seekg(stripOffsetsOffset, std::ios::beg);
        stripOffsets.resize(stripCount);
        for (uint32_t i = 0; i < stripCount; ++i) {
            stripOffsets[i] = readUInt32(in, littleEndian);
        }

        in.seekg(stripByteCountsOffset, std::ios::beg);
        stripByteCounts.resize(stripCount);
        for (uint32_t i = 0; i < stripCount; ++i) {
            stripByteCounts[i] = readUInt32(in, littleEndian);
        }
    }

    out.create(imageHeight, imageWidth, CV_8UC3);
    uint32_t rowsRead = 0;

    for (size_t si = 0; si < stripOffsets.size(); ++si) {
        uint32_t offset = stripOffsets[si];
        uint32_t byteCount = stripByteCounts[si];

        in.seekg(offset, std::ios::beg);
        std::vector<uint8_t> buffer(byteCount);
        in.read(reinterpret_cast<char*>(buffer.data()), byteCount);

        uint32_t rowsThisStrip = std::min(rowsPerStrip, imageHeight - rowsRead);
        size_t expectedBytes = static_cast<size_t>(rowsThisStrip) * imageWidth * 3;
        if (buffer.size() < expectedBytes) {
            std::cerr << "Ошибка: недостаточно данных в полосе" << std::endl;
            return false;
        }

        size_t idx = 0;
        for (uint32_t r = 0; r < rowsThisStrip; ++r) {
            cv::Vec3b* row = out.ptr<cv::Vec3b>(rowsRead + r);
            for (uint32_t c = 0; c < imageWidth; ++c) {
                row[c][2] = buffer[idx++];  // R
                row[c][1] = buffer[idx++];  // G
                row[c][0] = buffer[idx++];  // B
            }
        }

        rowsRead += rowsThisStrip;
    }

    return true;
}

double computePSNR(const Mat& I1, const Mat& I2) {
    Mat s1;
    absdiff(I1, I2, s1);
    s1.convertTo(s1, CV_32F);
    s1 = s1.mul(s1);
    Scalar s = sum(s1);
    double mse = s[0] / (double)(I1.total());
    if (mse == 0) return 100;
    return 10.0 * log10((255 * 255) / mse);
}

void smoothBorder(Mat& channel, int T, int A, int B, int C) {
    int rows = channel.rows;
    int cols = channel.cols;
    int sum = A + B + C;

    // Горизонтальные границы
    for (int r = 7; r < rows - 2; r += 8) {
        for (int col = 1; col < cols - 1; ++col) {
            uchar& p0 = channel.at<uchar>(r - 1, col);
            uchar& p1 = channel.at<uchar>(r, col);
            uchar& p2 = channel.at<uchar>(r + 1, col);
            uchar& p3 = channel.at<uchar>(r + 2, col);

            int d = abs(p1 - p2);
            if (d < T) {
                uchar p1_new = (A * p0 + B * p1 + C * p2) / sum;
                uchar p2_new = (A * p1 + B * p2 + C * p3) / sum;
                p1 = p1_new;
                p2 = p2_new;
            }
        }
    }

    // Вертикальные границы
    for (int c = 7; c < cols - 2; c += 8) {
        for (int row = 1; row < rows - 1; ++row) {
            uchar& p0 = channel.at<uchar>(row, c - 1);
            uchar& p1 = channel.at<uchar>(row, c);
            uchar& p2 = channel.at<uchar>(row, c + 1);
            uchar& p3 = channel.at<uchar>(row, c + 2);

            int d = abs(p1 - p2);
            if (d < T) {
                uchar p1_new = (A * p0 + B * p1 + C * p2) / sum;
                uchar p2_new = (A * p1 + B * p2 + C * p3) / sum;
                p1 = p1_new;
                p2 = p2_new;
            }
        }
    }
}

Mat generateGaussianKernel(int ksize, double sigma) {
    int half = ksize / 2;
    Mat kernel(ksize, ksize, CV_64F);
    double sum = 0.0;

    for (int y = -half; y <= half; ++y) {
        for (int x = -half; x <= half; ++x) {
            double value = exp(-(x * x + y * y) / (2 * sigma * sigma));
            kernel.at<double>(y + half, x + half) = value;
            sum += value;
        }
    }

    kernel /= sum;
    return kernel;
}

Mat applyConvolution(const Mat& src, const Mat& kernel) {
    int ksize = kernel.rows;
    int half = ksize / 2;
    Mat padded;
    copyMakeBorder(src, padded, half, half, half, half, BORDER_REFLECT);
    Mat result(src.size(), src.type());

    for (int y = 0; y < src.rows; ++y) {
        for (int x = 0; x < src.cols; ++x) {
            double sum = 0.0;
            for (int ky = -half; ky <= half; ++ky) {
                for (int kx = -half; kx <= half; ++kx) {
                    int yy = y + ky + half;
                    int xx = x + kx + half;
                    double pixel = padded.at<uchar>(yy, xx);
                    double weight = kernel.at<double>(ky + half, kx + half);
                    sum += pixel * weight;
                }
            }
            result.at<uchar>(y, x) = saturate_cast<uchar>(sum);
        }
    }
    return result;
}

void manualGaussianBlur(const Mat& input, Mat& output, double sigma) {
    int ksize = 2 * int(3 * sigma) + 1;
    if (ksize % 2 == 0) ksize += 1;

    Mat kernel = generateGaussianKernel(ksize, sigma);

    vector<Mat> channels;
    split(input, channels);
    for (auto& ch : channels)
        ch = applyConvolution(ch, kernel);

    merge(channels, output);
}

Mat applyDeblocking(const Mat& input, int T, double sigma, int a, int b, int c) {
    Mat ycrcb;
    cvtColor(input, ycrcb, COLOR_BGR2YCrCb);
    vector<Mat> channels;
    split(ycrcb, channels);

    smoothBorder(channels[0], T, a, b, c); // Яркость
    smoothBorder(channels[1], static_cast<int>(T * 1.5), a, b, c); // Cb
    smoothBorder(channels[2], static_cast<int>(T * 1.5), a, b, c); // Cr

    merge(channels, ycrcb);
    Mat output;
    cvtColor(ycrcb, output, COLOR_YCrCb2BGR);

    if (sigma > 0.0)
        generateGaussianKernel(output, output, sigma);

    return output;
}

void optimizeParameters(const Mat& original, const Mat& compressed, int& bestT, double& bestSigma, double& bestPSNR, int& bestA, int& bestB, int& bestC) {
    bestPSNR = -1.0;
    for (int T = 5; T <= 40; T += 5) {
        for (double sigma = 0.2; sigma <= 3.0; sigma += 0.2) {
            for (int a = 1; a <= 3; ++a) {
                for (int b = a * 2; b <= 9; ++b) {
                    int c = a;
                    Mat restored = applyDeblocking(compressed, T, sigma, a, b, c);
                    double psnr = computePSNR(original, restored);
                    if (psnr > bestPSNR) {
                        bestPSNR = psnr;
                        bestT = T;
                        bestSigma = sigma;
                        bestA = a;
                        bestB = b;
                        bestC = c;
                    }
                }
            }
        }
    }
}

int main() {
    Mat original;
    readTIFF("16_original.tif", original);
    Mat compressed;
    readTIFF("16_distorted.tif", compressed);

    if (original.empty() || compressed.empty()) {
        cerr << "Failed to load images." << endl;
        return -1;
    }

    double initialPSNR = computePSNR(original, compressed);
    cout << "Initial PSNR: " << initialPSNR << " dB" << endl;

    int bestT, bestA, bestB, bestC;
    double bestSigma, bestPSNR;
    optimizeParameters(original, compressed, bestT, bestSigma, bestPSNR, bestA, bestB, bestC);

    Mat finalResult = applyDeblocking(compressed, bestT, bestSigma, bestA, bestB, bestC);

    cout << "Best T: " << bestT << ", Best Sigma: " << bestSigma
         << ", Best A: " << bestA << ", Best B: " << bestB << ", Best C: " << bestC
         << ", Max PSNR: " << bestPSNR << " dB" << endl;

    imwrite("deblocked.png", finalResult);

    return 0;

}
