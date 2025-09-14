# Компилятор
CXX := g++

# Имя исполняемого файла
TARGET := image_processor

# Исходные файлы
SRC := main.cpp

# Флаги компиляции
CXXFLAGS := -Wall -Wextra -pedantic -O2 -g

# Флаги OpenCV
OPENCV_FLAGS := $(shell pkg-config --cflags --libs opencv4)

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(OPENCV_FLAGS)

clean:
	rm -f $(TARGET) *.png

.PHONY: all clean