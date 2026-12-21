# neuro

A single-header neural network library and CLI written in C.

![last commit](https://img.shields.io/github/last-commit/gamerzero9512/neuro?color=blue)
[![MIT license](https://img.shields.io/badge/license-MIT-yellow)](https://raw.githubusercontent.com/GamerZero9512/neuro/refs/heads/main/LICENSE)

## Library Features
- Configurable network architecture
- 11 activation functions
- Backpropagation training with gradient descent
- Save and load trained networks

## Usage
neuro can be used either as a single-header C library or through the CLI.

To use neuro in your own project, include `neuro.h` and define `NEURO_IMPLEMENTATION` in one of your source files:
```c
#define NEURO_IMPLEMENTATION
#include "neuro.h"
```

## CLI
The CLI allows you to create, train and run networks without writing any code.

For example, to train a network to approximate sin(x) over the range [-π, π]:

```sh
neuro train -a tanh -o linear -s 10000 -u 3.14159265 -l -3.14159265 sine.bin 'sin(x0)'
```

Run `neuro help` for a list of commands and options.

## Compile from source
```sh
git clone https://github.com/GamerZero9512/neuro.git
cd neuro
make
```

## Install with [compak](https://github.com/GamerZero9512/compak)
```sh
git clone https://github.com/GamerZero9512/neuro.git
cd neuro
sudo compak -p . -i neuro.tar.xz
```

## Dependencies
- [tinyexpr](https://github.com/codeplea/tinyexpr) for the CLI
