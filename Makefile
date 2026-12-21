CC ?= cc

ifeq ($(OS),Windows_NT)
	TARGET ?= neuro.exe
else
	TARGET ?= neuro
endif

.PHONY: clean

$(TARGET): cli/cli.c
	$(CC) -O2 -Wall -Wextra -o $(TARGET) -Icli -I. cli/cli.c cli/tinyexpr.c -lm

clean:
	rm -f $(TARGET)
