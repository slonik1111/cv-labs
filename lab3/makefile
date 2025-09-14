CXX = g++
CXXFLAGS = -std=c++11 -Wall
PKG_CONFIG_ARGS = opencv4

# Получаем флаги для компиляции и линковки OpenCV
CXXFLAGS += $(shell pkg-config --cflags $(PKG_CONFIG_ARGS))
LDLIBS += $(shell pkg-config --libs $(PKG_CONFIG_ARGS))

TARGET = rotation
SRC = main.cpp
OBJ = $(SRC:.cpp=.o)

.PHONY: all clean run

all: $(TARGET)

$(TARGET): $(OBJ)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LDLIBS)  # <-- ТАБ здесь

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@  # <-- ТАБ здесь

clean:
	rm -f $(TARGET) $(OBJ) rotated_nearest.png rotated_bilinear.png test_input.png

run: all
	./$(TARGET) test 45  # <-- ТАБ здесь (если есть команды после run)