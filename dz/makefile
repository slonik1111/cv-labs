# Имя исполняемого файла
TARGET = deblock

# Компилятор и флаги
CXX = g++
CXXFLAGS = -std=c++17 `pkg-config --cflags opencv4`
LDFLAGS = `pkg-config --libs opencv4`

# Исходные файлы
SRCS = main.cpp
OBJS = $(SRCS:.cpp=.o)

# Цель по умолчанию
all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) -o $@ $^ $(LDFLAGS)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Очистка
clean:
	rm -f $(TARGET) $(OBJS)
