CC ?= cc

PREFIX ?= /usr
DESTDIR ?=

ifeq ($(OS),Windows_NT)
	TARGET ?= neuro.exe
else
	TARGET ?= neuro
endif

.PHONY: clean install

$(TARGET): cli/cli.c
	$(CC) -O2 -Wall -Wextra -o $(TARGET) -Icli -I. cli/cli.c cli/tinyexpr.c -lm

install:
	install -Dm755 neuro $(DESTDIR)$(PREFIX)/bin/neuro
	install -Dm644 neuro.h $(DESTDIR)$(PREFIX)/include/neuro.h

clean:
	rm -f $(TARGET)
