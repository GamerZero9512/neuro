#define NEURO_IMPLEMENTATION
#include "neuro.h"
#include "tinyexpr.h"
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <errno.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>

/* ==================== ARG PARSING ==================== */

#define ARGP_INITIAL                                                         \
  for(i = 2; i < argc; i++) {                                                \
    arg = argv[i];                                                           \
    if(strcmp(arg, "--") == 0) {                                             \
      i++;                                                                   \
      break;                                                                 \
    }                                                                        \
    if(arg[0] != '-' || arg[1] == '\0') {                                    \
      input = arg;                                                           \
      i++;                                                                   \
      break;                                                                 \
    }                                                                        \
    for(j = 1; arg[j]; j++) {                                                \
      switch(arg[j]) {

#define ARGP_GETARG                                                          \
          if(arg[j + 1]) output = &arg[j + 1];                               \
          else if(++i < argc) output = argv[i];                              \
          else {                                                             \
            fprintf(stderr, "flag '%c' requires an argument\n", arg[j]);     \
            return 1;                                                        \
          }                                                                  \
          j = strlen(arg) - 1;

#define ARGP_FINAL                                                           \
        default:                                                             \
          fprintf(stderr, "unrecognised flag: '%c'\n"                        \
                          "try '-h' for help\n", arg[j]);                    \
          return 1;                                                          \
      }                                                                      \
    }                                                                        \
  }

#define ARGP_GETFILENAME(type)                                               \
  while(i < argc) {                                                          \
    if(input) {                                                              \
      fprintf(stderr, "too many " type " files\n");                          \
      return 1;                                                              \
    }                                                                        \
    input = argv[i++];                                                       \
  }

#define ARGP_LOADINFILE                                                      \
  while(i < argc) {                                                          \
    if(input) {                                                              \
      fprintf(stderr, "too many input files\n");                             \
      return 1;                                                              \
    }                                                                        \
    input = argv[i++];                                                       \
  }                                                                          \
  if(input) {                                                                \
    if(strcmp(input, "-") == 0) in = stdin;                                  \
    else {                                                                   \
      in = fopen(input, "rb");                                               \
      if(!in) {                                                              \
        fprintf(stderr, "error opening '%s': %s\n", input, strerror(errno)); \
        return 1;                                                            \
      }                                                                      \
    }                                                                        \
  }

#define ARGP_LOADOUTFILE                                                     \
  while(i < argc) {                                                          \
    if(input) {                                                              \
      fprintf(stderr, "too many output files\n");                            \
      return 1;                                                              \
    }                                                                        \
    input = argv[i++];                                                       \
  }                                                                          \
  if(input) {                                                                \
    if(strcmp(input, "-") == 0) in = stdout;                                 \
    else {                                                                   \
      in = fopen(input, "wb");                                               \
      if(!in) {                                                              \
        fprintf(stderr, "error opening '%s': %s\n", input, strerror(errno)); \
        return 1;                                                            \
      }                                                                      \
    }                                                                        \
  }

/* ==================== FUNCTIONS ==================== */

int export_hidden_layer(const neuro_network *network, int layer, const char *activation, FILE *output) {
  const neuro_layer *current;
  int i, j;

  current = &network->hidden[layer];

  if(current->weights == NULL || current->biases == NULL) return -1;

  for(j = 0; j < current->neurons; j++) {
    if(fprintf(output, "h_{%d,%d} &= \\operatorname{%s}\\left(%.17g", layer + 1, j, activation,
               current->biases[j]) < 0) return -1;

    for(i = 0; i < current->inputs; i++) {
      if(fprintf(output, " %+.17g\\cdot ", current->weights[j * current->inputs + i]) < 0) return -1;

      if(layer == 0) { if(fprintf(output, "x_{%d}", i) < 0)           return -1; }
      else           { if(fprintf(output, "h_{%d,%d}", layer, i) < 0) return -1; }
    }

    if(fprintf(output, "\\right)\\\\\n") < 0) return -1;
  }

  return 0;
}

int export_output_layer(const neuro_network *network, const char *activation, FILE *output) {
  int inputs, i, j;

  if(network->output_weights == NULL || network->output_biases == NULL) return -1;

  if(network->config.layers > 0) inputs = network->hidden[network->config.layers - 1].neurons;
  else                           inputs = network->config.inputs;

  for(j = 0; j < network->config.outputs; j++) {
    if(fprintf(output, "y_{%d} &= \\operatorname{%s}\\left(%.17g", j, activation, network->output_biases[j]) < 0)
      return -1;

    for(i = 0; i < inputs; i++) {
      if(fprintf(output, " %+.17g\\cdot ", network->output_weights[j * inputs + i]) < 0) return -1;

      if(network->config.layers > 0) { if(fprintf(output, "h_{%d,%d}", network->config.layers, i) < 0) return -1; }
      else                           { if(fprintf(output, "x_{%d}", i) < 0)                            return -1; }
    }

    if(fprintf(output, "\\right)\\\\\n") < 0) return -1;
  }

  return 0;
}

int neuro_network_export_latex(const neuro_network *network, const char *activation, const char *output_activation,
                               FILE *output) {
  int i;

  if(network == NULL || activation == NULL || output == NULL) return -1;

  if(output_activation == NULL) output_activation = activation;

  if(network->config.inputs <= 0 || network->config.outputs <= 0 || network->config.layers < 0) return -1;

  if(network->config.layers > 0 && network->hidden == NULL) return -1;

  if(fputs("\\[\n\\begin{aligned}\n", output) == EOF) return -1;

  for(i = 0; i < network->config.layers; i++) if(export_hidden_layer(network, i, activation, output) != 0) return -1;

  if(export_output_layer(network, output_activation, output) != 0) return -1;

  if(fputs("\\end{aligned}\n\\]\n", output) == EOF) return -1;

  return 0;
}

char *modelFile = NULL;

double best_loss = 999999999; /* Some arbitrary large value */

int log_func(neuro_network *n, int epoch, int epochs, double loss, double rate, double error) {
  if(epochs) printf("epoch %d/%d | loss %.12f | rate %.8f | error %.12f", epoch + 1, epochs, loss, rate, error);
  else       printf("epoch %d | loss %.12f | rate %.8f | error %.12f", epoch + 1, loss, rate, error);
  if(!isfinite(loss)) { /* stop without saving */
    fputc('\n', stdout);
    return 0;
  }
  if(epoch % 500 == 0) {
    if(loss < best_loss) { /* don't overwrite a good model with a worse one */
      best_loss = loss;
      if(neuro_save(n, modelFile)) printf("  saved to '%s'", modelFile);
      else                         printf("  failed to save '%s'", modelFile);
    }
  }
  fputc('\n', stdout);
  return 1;
}

/* ==================== MAIN ==================== */

int main(int argc, char **argv) {
  const char *help_message = "neuro: cli neural network manager\n"
                             "\n"
                             "usage: %s operation [flags] [filename]\n"
                             "\n"
                             "operations:\n"
                             "  help       show this help message\n"
                             "  init       initialise a new network\n"
                             "  config     show model configuration\n"
                             "  predict    run the model on specified inputs\n"
                             "  expr       convert a neural network to a LaTeX equation\n"
                             "  train      train a model to predict an expression\n"
                             "\n"
                             "note: use '%s operation -h' to show operation help\n";
  neuro_network network = {0};
  neuro_config config;
  int i, j;
  char *arg, *input = NULL, *output;

  if(argc < 2) {
    printf(help_message, argv[0], argv[0]);
    return 0;
  }

  if(!strcmp(argv[1], "help")) {
    printf(help_message, argv[0], argv[0]);
    return 0;
  } else if(!strcmp(argv[1], "init")) {
    config.activation                   = neuro_linear; /* Use neuro_linear as a placeholder */
    config.activation_derivative        = neuro_linear;
    config.output_activation            = neuro_linear;
    config.output_activation_derivative = neuro_linear;
    /* Some safe defaults for mathematical approximations */
    config.neurons = 16;
    config.layers = 2;
    config.inputs = 1;
    config.outputs = 1;
    config.rate = 0.001;
    config.decay = 0.0001;
    config.weight_decay = 0.01;
    config.optimiser = NEURO_SGD;
    ARGP_INITIAL
      case 'h':
        printf("neuro init: initialise a new network\n"
               "\n"
               "usage: %s init [flags] filename\n"
               "\n"
               "flags:\n"
               "  -h            show this help message\n"
               "  -n neurons    set the amount of neurons per hidden layer\n"
               "  -l layers     set the amount of hidden layers\n"
               "  -i inputs     set the amount of inputs\n"
               "  -o outputs    set the amount of outputs\n"
               "  -r rate       set initial learning rate\n"
               "  -d rate       set decay rate of learning rate\n"
               "  -w rate       set weight decay rate for adam\n"
               "  -O optimiser  set the training optimiser\n"
               "  -s seed       set the seed for parameter generation\n"
               "\n"
               "note: optimiser must be one of: sgd, adam, adamw\n", argv[0]);
        return 0;
      case 'n':
        ARGP_GETARG
        config.neurons = atoi(output);
        break;
      case 'l':
        ARGP_GETARG
        config.layers = atoi(output);
        break;
      case 'i':
        ARGP_GETARG
        config.inputs = atoi(output);
        break;
      case 'o':
        ARGP_GETARG
        config.outputs = atoi(output);
        break;
      case 'r':
        ARGP_GETARG
        config.rate = atof(output);
        break;
      case 'd':
        ARGP_GETARG
        config.decay = atof(output);
        break;
      case 'w':
        ARGP_GETARG
        config.weight_decay = atof(output);
        break;
      case 'O':
        ARGP_GETARG
        if(!strcmp(output, "sgd") || !strcmp(output, "SGD")) config.optimiser = NEURO_SGD;
        else if(!strcmp(output, "adam") || !strcmp(output, "Adam")) config.optimiser = NEURO_ADAM;
        else if(!strcmp(output, "adamw") || !strcmp(output, "AdamW")) config.optimiser = NEURO_ADAMW;
        else {
          fprintf(stderr, "unrecognised optimiser: '%s'\n", output);
          return 1;
        }
        break;
      case 's':
        ARGP_GETARG
        srand(atoi(output));
        break;
    ARGP_FINAL
    ARGP_GETFILENAME("output")
    if(!input) {
      fprintf(stderr, "insufficient output files\n");
      return 1;
    }
    if(!neuro_init(&network, config)) {
      fprintf(stderr, "error initialising network\n");
      return 1;
    }
    if(!neuro_save(&network, input)) {
      fprintf(stderr, "error writing network\n");
      return 1;
    }
    return 0;
  } else if(!strcmp(argv[1], "config")) {
    char *optimiser;
    ARGP_INITIAL
      case 'h':
        printf("neuro config: show model configuration\n"
               "\n"
               "usage: %s config [flags] filename\n"
               "\n"
               "flags:\n"
               "  -h          show this help message\n", argv[0]);
        return 0;
    ARGP_FINAL
    ARGP_GETFILENAME("input")
    if(!input) {
      fprintf(stderr, "insufficient input files\n");
      return 1;
    }
    if(!neuro_load(&network, input, neuro_linear, neuro_linear, neuro_linear, neuro_linear)) {
      fprintf(stderr, "error loading network\n");
      return 1;
    }

    switch(network.config.optimiser) {
      case NEURO_SGD:   optimiser = "SGD";       break;
      case NEURO_ADAM:  optimiser = "Adam";      break;
      case NEURO_ADAMW: optimiser = "AdamW";     break;
      default:          optimiser = "<unknown>"; break;
    }

    printf("model '%s' configuration:\n"
           "   neurons per layer: %d\n"
           "       hidden layers: %d\n"
           "              inputs: %d\n"
           "             outputs: %d\n"
           "  initial learn rate: %g\n"
           "    learn decay rate: %g\n"
           "    total parameters: %d\n"
           "           optimiser: %s\n"
           "   weight decay rate: %g\n",
      input, network.config.neurons, network.config.layers, network.config.inputs, network.config.outputs,
      network.config.rate, network.config.decay,
      (network.config.inputs * network.config.neurons + network.config.neurons) + (network.config.layers - 1) *
      (network.config.neurons * network.config.neurons + network.config.neurons) + (network.config.neurons *
      network.config.outputs + network.config.outputs), optimiser, network.config.weight_decay);
    return 0;
  } else if(!strcmp(argv[1], "predict")) {
    neuro_activation_fn activation = neuro_tanh, output_activation = neuro_linear;
    neuro_derivative_fn derivative = neuro_tanh_derivative, output_derivative = neuro_linear_derivative;
    ARGP_INITIAL
      case 'h':
        printf("neuro predict: run the model on specified inputs\n"
               "\n"
               "usage: %s predict [flags] filename inputs...\n"
               "\n"
               "flags:\n"
               "  -h               show this help message\n"
               "  -a activation    set the activation function\n"
               "  -o activation    set the output layer activation function\n"
               "\n"
               "note: activation must be one of: linear, relu, leakyrelu, sigmoid, tanh, softsign, elu, selu, gelu,"
               "silu, mish\n", argv[0]);
        return 0;
      case 'a':
        ARGP_GETARG
             if(!strcmp(output, "linear"))   {activation = neuro_linear;    derivative = neuro_linear_derivative;   }
        else if(!strcmp(output, "relu"))     {activation = neuro_relu;      derivative = neuro_relu_derivative;     }
        else if(!strcmp(output, "leakyrelu")){activation = neuro_leakyrelu; derivative = neuro_leakyrelu_derivative;}
        else if(!strcmp(output, "sigmoid"))  {activation = neuro_sigmoid;   derivative = neuro_sigmoid_derivative;  }
        else if(!strcmp(output, "tanh"))     {activation = neuro_tanh;      derivative = neuro_tanh_derivative;     }
        else if(!strcmp(output, "softsign")) {activation = neuro_softsign;  derivative = neuro_softsign_derivative; }
        else if(!strcmp(output, "elu"))      {activation = neuro_elu;       derivative = neuro_elu_derivative;      }
        else if(!strcmp(output, "selu"))     {activation = neuro_selu;      derivative = neuro_selu_derivative;     }
        else if(!strcmp(output, "gelu"))     {activation = neuro_gelu;      derivative = neuro_gelu_derivative;     }
        else if(!strcmp(output, "silu"))     {activation = neuro_silu;      derivative = neuro_silu_derivative;     }
        else if(!strcmp(output, "mish"))     {activation = neuro_mish;      derivative = neuro_mish_derivative;     }
        else {
          fprintf(stderr, "unrecognised activation: '%s'\n", output);
          return 1;
        }
        break;
      case 'o':
        ARGP_GETARG
             if(!strcmp(output, "linear"))   {output_activation = neuro_linear;
                                              output_derivative = neuro_linear_derivative;}
        else if(!strcmp(output, "relu"))     {output_activation = neuro_relu;
                                              output_derivative = neuro_relu_derivative;}
        else if(!strcmp(output, "leakyrelu")){output_activation = neuro_leakyrelu;
                                              output_derivative = neuro_leakyrelu_derivative;}
        else if(!strcmp(output, "sigmoid"))  {output_activation = neuro_sigmoid;
                                              output_derivative = neuro_sigmoid_derivative;}
        else if(!strcmp(output, "tanh"))     {output_activation = neuro_tanh;
                                              output_derivative = neuro_tanh_derivative;}
        else if(!strcmp(output, "softsign")) {output_activation = neuro_softsign;
                                              output_derivative = neuro_softsign_derivative;}
        else if(!strcmp(output, "elu"))      {output_activation = neuro_elu;
                                              output_derivative = neuro_elu_derivative;}
        else if(!strcmp(output, "selu"))     {output_activation = neuro_selu;
                                              output_derivative = neuro_selu_derivative;}
        else if(!strcmp(output, "gelu"))     {output_activation = neuro_gelu;
                                              output_derivative = neuro_gelu_derivative;}
        else if(!strcmp(output, "silu"))     {output_activation = neuro_silu;
                                              output_derivative = neuro_silu_derivative;}
        else if(!strcmp(output, "mish"))     {output_activation = neuro_mish;
                                              output_derivative = neuro_mish_derivative;}
        else {
          fprintf(stderr, "unrecognised activation: '%s'\n", output);
          return 1;
        }
        break;
    ARGP_FINAL
    if(!input) {
      if(i >= argc) {
        fprintf(stderr, "insufficient input files\n");
        return 1;
      }
      input = argv[i++];
    }

    if(!neuro_load(&network, input, activation, derivative, output_activation, output_derivative)) {
      fprintf(stderr, "error loading network\n");
      return 1;
    }

    {
      double *inputs = calloc(network.config.inputs, sizeof(double));
      double *outputs = calloc(network.config.outputs, sizeof(double));

      if(!inputs || !outputs) {
        fprintf(stderr, "memory allocation failure\n");
        if(inputs) free(inputs);
        if(outputs) free(outputs);
        return 1;
      }

      if(argc - i != network.config.inputs) {
        fprintf(stderr, "%s inputs to network\n", (argc - i > network.config.inputs) ? "too many" : "insufficient");
        free(inputs);
        free(outputs);
        return 1;
      }

      j = 0;
      while(j < network.config.inputs) inputs[j++] = atof(argv[i++]);
      
      if(!neuro_predict(&network, inputs, outputs)) {
        fprintf(stderr, "failure running model\n");
        free(inputs);
        free(outputs);
        return 1;
      }

      fputc('[', stdout);
      for(j = 0; j < network.config.outputs; j++) {
        printf("%g", outputs[j]);
        if(j < network.config.outputs - 1) printf(", ");
      }
      printf("]\n");

      free(inputs);
      free(outputs);
    }
    return 0;
  } else if(!strcmp(argv[1], "expr")) {
    char *activation = "tanh", *output_activation = "";
    FILE *out = stdout;
    ARGP_INITIAL
      case 'h':
        printf("neuro expr: convert a neural network to a LaTeX equation\n"
               "\n"
               "usage: %s expr [flags] filename\n"
               "\n"
               "flags:\n"
               "  -h             show this help message\n"
               "  -a activation  set the activation function\n"
               "  -O activation  set the output layer activation function\n"
               "  -o filename    write the expression to a file\n", argv[0]);
        return 0;
      case 'a':
        ARGP_GETARG
        activation = output;
        break;
      case 'O':
        ARGP_GETARG
        output_activation = output;
        break;
      case 'o':
        ARGP_GETARG
        out = fopen(output, "w");
        if(!out) {
          fprintf(stderr, "error opening '%s': %s\n", output, strerror(errno));
          return 1;
        }
        break;
    ARGP_FINAL
    if(!input) {
      if(i >= argc) {
        fprintf(stderr, "insufficient input files\n");
        return 1;
      }
      input = argv[i++];
    }
    if(!neuro_load(&network, input, neuro_linear, neuro_linear, neuro_linear, neuro_linear)) {
      fprintf(stderr, "error loading network\n");
      return 1;
    }
    if(neuro_network_export_latex(&network, activation, output_activation, out) < 0) {
      if(out != stdout) fclose(out);
      return 1;
    }
    if(out != stdout) fclose(out);
    return 0;
  } else if(!strcmp(argv[1], "train")) {
    neuro_activation_fn activation = neuro_tanh, output_activation = neuro_linear;
    neuro_derivative_fn derivative = neuro_tanh_derivative, output_derivative = neuro_linear_derivative;
    double upper = 10, lower = -10;
    int epochs = 0, batches = 32, batches_unset = 1;
    size_t samples = 10000;
    ARGP_INITIAL
      case 'h':
        printf("neuro train: train a model to predict an expression\n"
               "\n"
               "usage: %s train [flags] filename expression\n"
               "\n"
               "flags:\n"
               "  -h               show this help message\n"
               "  -a activation    set the activation function\n"
               "  -o activation    set the output layer activation function\n"
               "  -s samples       set amount of training samples\n"
               "  -u number        set upper bound of training samples\n"
               "  -l number        set lower bound of training samples\n"
               "  -e epochs        set the amount of training epochs\n"
               "  -b batches       set the amount of samples per optimiser update\n"
               "\n"
               "note: activation must be one of: linear, relu, leakyrelu, sigmoid, tanh, softsign, elu, selu, gelu, "
               "silu, mish\n", argv[0]);
        return 0;
      case 'a':
        ARGP_GETARG
             if(!strcmp(output, "linear"))    { activation = neuro_linear;    derivative = neuro_linear_derivative;   }
        else if(!strcmp(output, "relu"))      { activation = neuro_relu;      derivative = neuro_relu_derivative;     }
        else if(!strcmp(output, "leakyrelu")) { activation = neuro_leakyrelu; derivative = neuro_leakyrelu_derivative;}
        else if(!strcmp(output, "sigmoid"))   { activation = neuro_sigmoid;   derivative = neuro_sigmoid_derivative;  }
        else if(!strcmp(output, "tanh"))      { activation = neuro_tanh;      derivative = neuro_tanh_derivative;     }
        else if(!strcmp(output, "softsign"))  { activation = neuro_softsign;  derivative = neuro_softsign_derivative; }
        else if(!strcmp(output, "elu"))       { activation = neuro_elu;       derivative = neuro_elu_derivative;      }
        else if(!strcmp(output, "selu"))      { activation = neuro_selu;      derivative = neuro_selu_derivative;     }
        else if(!strcmp(output, "gelu"))      { activation = neuro_gelu;      derivative = neuro_gelu_derivative;     }
        else if(!strcmp(output, "silu"))      { activation = neuro_silu;      derivative = neuro_silu_derivative;     }
        else if(!strcmp(output, "mish"))      { activation = neuro_mish;      derivative = neuro_mish_derivative;     }
        else {
          fprintf(stderr, "unrecognised activation: '%s'\n", output);
          return 1;
        }
        break;
      case 'o':
        ARGP_GETARG
             if(!strcmp(output, "linear"))   {output_activation = neuro_linear;
                                              output_derivative = neuro_linear_derivative;}
        else if(!strcmp(output, "relu"))     {output_activation = neuro_relu;
                                              output_derivative = neuro_relu_derivative;}
        else if(!strcmp(output, "leakyrelu")){output_activation = neuro_leakyrelu;
                                              output_derivative = neuro_leakyrelu_derivative;}
        else if(!strcmp(output, "sigmoid"))  {output_activation = neuro_sigmoid;
                                              output_derivative = neuro_sigmoid_derivative;}
        else if(!strcmp(output, "tanh"))     {output_activation = neuro_tanh;
                                              output_derivative = neuro_tanh_derivative;}
        else if(!strcmp(output, "softsign")) {output_activation = neuro_softsign;
                                              output_derivative = neuro_softsign_derivative;}
        else if(!strcmp(output, "elu"))      {output_activation = neuro_elu;
                                              output_derivative = neuro_elu_derivative;}
        else if(!strcmp(output, "selu"))     {output_activation = neuro_selu;
                                              output_derivative = neuro_selu_derivative;}
        else if(!strcmp(output, "gelu"))     {output_activation = neuro_gelu;
                                              output_derivative = neuro_gelu_derivative;}
        else if(!strcmp(output, "silu"))     {output_activation = neuro_silu;
                                              output_derivative = neuro_silu_derivative;}
        else if(!strcmp(output, "mish"))     {output_activation = neuro_mish;
                                              output_derivative = neuro_mish_derivative;}
        else {
          fprintf(stderr, "unrecognised activation: '%s'\n", output);
          return 1;
        }
        break;
      case 's':
        ARGP_GETARG
        samples = atoll(output);
        break;
      case 'u':
        ARGP_GETARG
        upper = atof(output);
        break;
      case 'l':
        ARGP_GETARG
        lower = atof(output);
        break;
      case 'e':
        ARGP_GETARG
        epochs = atoi(output);
        break;
      case 'b':
        ARGP_GETARG
        batches = atoi(output);
        batches_unset = 0;
        break;
    ARGP_FINAL
    if(!input) {
      if(i >= argc) {
        fprintf(stderr, "insufficient input files\n");
        return 1;
      }
      input = argv[i++];
    }
    if(!neuro_load(&network, input, activation, derivative, output_activation, output_derivative)) {
      fprintf(stderr, "error loading network\n");
      return 1;
    }
    if(batches_unset && network.config.optimiser == NEURO_SGD) batches = 1;
    modelFile = input;
    if(argc - i != 1) {
      fprintf(stderr, (argc - i > 1) ? "too many expressions\n" : "expected an expression\n");
      return 1;
    }
    {
      int j, k, error, count = 1, success = 0;
      int input_count = network.config.inputs;
      int output_count = network.config.outputs;

      double *variables = NULL;
      double *inputs = NULL;
      double *targets = NULL;

      char (*names)[32] = NULL;
      char *expression = NULL;
      char *part, *next;

      te_variable *bindings = NULL;
      te_expr **compiled = NULL;

      size_t sample, index;

      /* Validate training parameters */
      if(epochs < 0 || samples == 0 || samples > INT_MAX || !isfinite(lower) || !isfinite(upper) || lower >= upper) {
        fprintf(stderr, "invalid training parameters\n");
        goto cleanup;
      }

      /* Count the output expressions */
      for(part = argv[i]; *part; part++) if(*part == ';') count++;

      if(count != output_count) {
        fprintf(stderr, "expected %d output expressions, got %d\n", output_count, count);
        goto cleanup;
      }

      /* Prevent allocation size overflow */
      if(samples > SIZE_MAX / sizeof(double) / (size_t)input_count ||
         samples > SIZE_MAX / sizeof(double) / (size_t)output_count) {
        fprintf(stderr, "too many training samples\n");
        goto cleanup;
      }

      variables = calloc((size_t)input_count, sizeof(*variables));
      names = malloc((size_t)input_count * sizeof(*names));
      bindings = calloc((size_t)input_count, sizeof(*bindings));
      compiled = calloc((size_t)output_count, sizeof(*compiled));

      inputs = malloc(samples * (size_t)input_count * sizeof(*inputs));
      targets = malloc(samples * (size_t)output_count * sizeof(*targets));

      expression = malloc(strlen(argv[i]) + 1);

      if(!variables || !names || !bindings || !compiled || !inputs || !targets || !expression) {
        fprintf(stderr, "memory allocation failed\n");
        goto cleanup;
      }

      strcpy(expression, argv[i]);

      /* Register x0, x1, x2, ... */
      for(j = 0; j < input_count; j++) {
        snprintf(names[j], sizeof(names[j]), "x%d", j);

        bindings[j].name = names[j];
        bindings[j].address = &variables[j];
        bindings[j].type = TE_VARIABLE;
        bindings[j].context = NULL;
      }

      /* Compile each output expression */
      part = expression;

      for(j = 0; j < output_count; j++) {
        next = strchr(part, ';');

        if(next) *next++ = '\0';

        compiled[j] = te_compile(part, bindings, input_count, &error);

        if(!compiled[j]) {
          fprintf(stderr, "invalid expression %d at position %d\n", j, error);
          goto cleanup;
        }

        part = next;
      }

      /* Generate training data */
      for(sample = 0; sample < samples; sample++) {
        for(j = 0; j < input_count; j++) {
          double r = (double)rand() / (double)RAND_MAX;

          variables[j] = lower + r * (upper - lower);

          index = sample * (size_t)input_count + j;
          inputs[index] = variables[j];
        }

        for(k = 0; k < output_count; k++) {
          double value = te_eval(compiled[k]);

          if(!isfinite(value)) {
            fprintf(stderr, "expression %d produced an invalid value at sample %zu\n", k, sample);
            goto cleanup;
          }

          index = sample * (size_t)output_count + k;
          targets[index] = value;
        }
      }

      printf("generated %zu training samples\n", samples);

      if(!epochs) {
        if(!neuro_trainInfinite(&network, inputs, targets, (int)samples, batches, log_func)) {
          fprintf(stderr, "training failed\n");
          goto cleanup;
        }
      } else {
        if(!neuro_train(&network, inputs, targets, (int)samples, epochs, batches, log_func)) {
          fprintf(stderr, "training failed\n");
          goto cleanup;
        }
      }

      if(!neuro_save(&network, input)) {
        fprintf(stderr, "error saving network\n");
        goto cleanup;
      }

      success = 1;

    cleanup:
      if(compiled) for(j = 0; j < output_count; j++) if(compiled[j]) te_free(compiled[j]);

      free(compiled);
      free(bindings);
      free(names);
      free(variables);
      free(expression);
      free(inputs);
      free(targets);

      neuro_free(&network);

      return success ? 0 : 1;
    }
  } else {
    fprintf(stderr, "invalid operation: '%s'\ntry '%s help' for help\n", argv[1], argv[0]);
    return 1;
  }
  return 0;
}
