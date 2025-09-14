# Компилятор
CXX := g++

# Имя исполняемого файла
TARGET := image_filters

# Исходные файлы
SRC := main.cpp

# Флаги компиляции
CXXFLAGS := -Wall -Wextra -pedantic -O2 -g -std=c++11

# Флаги OpenCV
LDFLAGS := $(shell pkg-config --cflags --libs opencv4)

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDFLAGS)

clean:
	rm -f $(TARGET) *.png

.PHONY: all clean