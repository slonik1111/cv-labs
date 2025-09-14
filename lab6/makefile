# Компилятор и флаги
CXX := g++
CXXFLAGS := -std=c++11 -Wall -Wextra -O3
LDFLAGS := `pkg-config --libs opencv4`
INC := `pkg-config --cflags opencv4`

# Исходные файлы и выходной бинарник
SRC := main.cpp
TARGET := circle_detector

# Правила сборки
all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(INC) $^ -o $@ $(LDFLAGS)

clean:
	rm -f $(TARGET) *.png

run:
	./$(TARGET)

.PHONY: all clean run