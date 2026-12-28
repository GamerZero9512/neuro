CC ?= cc

PREFIX ?= /usr
DESTDIR ?=
MANDIR ?= $(PREFIX)/share/man

CFLAGS ?= -O2 -Wall -Wextra

ifeq ($(OS),Windows_NT)
	TARGET ?= neuro.exe
else
	TARGET ?= neuro
endif

.PHONY: clean install

$(TARGET): cli/cli.c
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) -o $(TARGET) -Icli -I. cli/cli.c cli/tinyexpr.c -lm

install:
	install -Dm755 neuro $(DESTDIR)$(PREFIX)/bin/neuro
	install -Dm644 neuro.h $(DESTDIR)$(PREFIX)/include/neuro.h
	install -Dm644 man/neuro.1 $(DESTDIR)$(MANDIR)/man1/neuro.1
	install -Dm644 man/neuro.3 $(DESTDIR)$(MANDIR)/man3/neuro.3

clean:
	rm -f $(TARGET)
