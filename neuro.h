#ifndef NEURO_H
#define NEURO_H

#include <stddef.h>

/* ==================== PUBLIC ==================== */

typedef double (*neuro_activation_fn)(double);
typedef double (*neuro_derivative_fn)(double);

typedef enum {
  NEURO_SGD,
  NEURO_ADAM,
  NEURO_ADAMW
} neuro_optimiser;

typedef struct {
  int neurons, layers, inputs, outputs;
  double rate, decay, weight_decay;

  neuro_activation_fn activation;
  neuro_derivative_fn activation_derivative;

  neuro_activation_fn output_activation;
  neuro_derivative_fn output_activation_derivative;

  neuro_optimiser optimiser;
} neuro_config;

typedef struct {
  int inputs, neurons;
  double *weights, *biases, *outputs, *preactivations, *deltas, *weights_m, *weights_v, *biases_m, *biases_v,
         *weights_g, *biases_g;
} neuro_layer;

typedef struct {
  neuro_config config;
  neuro_layer *hidden;
  double *output_weights, *output_biases, *output_values, *output_deltas, *input_buffer, *output_preactivations,
         *output_weights_m, *output_weights_v, *output_biases_m, *output_biases_v, *output_weights_g, *output_biases_g;
  size_t optimiser_step;
} neuro_network;

typedef struct {
  int epochs, samples;
  double loss, error;
} neuro_train_result;

/* Callbacks */
typedef int (*neuro_log_fn)(neuro_network*, int, int, double, double, double);
/* network, epoch, total epochs (0 if infinite), avg loss, rate, avg error */

/* Activations */
double neuro_linear(double x);
double neuro_linear_derivative(double x);
double neuro_relu(double x);
double neuro_relu_derivative(double x);
double neuro_leakyrelu(double x);
double neuro_leakyrelu_derivative(double x);
double neuro_sigmoid(double x);
double neuro_sigmoid_derivative(double x);
double neuro_tanh(double x);
double neuro_tanh_derivative(double x);
double neuro_softsign(double x);
double neuro_softsign_derivative(double x);
double neuro_elu(double x);
double neuro_elu_derivative(double x);
double neuro_selu(double x);
double neuro_selu_derivative(double x);
double neuro_gelu(double x);
double neuro_gelu_derivative(double x);
double neuro_silu(double x);
double neuro_silu_derivative(double x);
double neuro_mish(double x);
double neuro_mish_derivative(double x);

/* Network management */
int neuro_init(neuro_network *network, neuro_config config);
void neuro_free(neuro_network *network);

/* Prediction */
int neuro_predict(neuro_network *network, const double *input, double *output);

/* Training */
int neuro_train(neuro_network *n, const double *inputs, const double *expected_outputs, int samples, int epochs,
                int batch_size, neuro_log_fn log_function);
int neuro_trainInfinite(neuro_network *n, const double *inputs, const double *expected_outputs, int samples,
                        int batch_size, neuro_log_fn log_function);

/* Persistence */
int neuro_save(const neuro_network *network, const char *path);
int neuro_load(neuro_network *network, const char *path, neuro_activation_fn activation,
               neuro_derivative_fn activation_derivative, neuro_activation_fn output_activation,
               neuro_derivative_fn output_activation_derivative);

/* ==================== IMPLEMENTATION ==================== */

#ifdef NEURO_IMPLEMENTATION

#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <time.h>

/* ==================== PRIVATE ==================== */

#define NEURO_MAGIC 0x4E455552u /* "NEUR" */
#define NEURO_VERSION 2u
/*
  NEURO_VERSION changelog:
  1  Initial release
  2  Added Adam and AdamW, optimiser state is stored in the network file
*/

static double neuro_random(double min, double max) {
  return min + ((double)rand() / (double)RAND_MAX) * (max - min);
}

static int neuro_valid_config(const neuro_config *c) {
  return c && c->neurons > 0 && c->layers > 0 && c->inputs > 0 && c->outputs > 0 && c->rate > 0.0 && c->decay >= 0.0 &&
         c->weight_decay >= 0.0 && c->optimiser >= NEURO_SGD && c->optimiser <= NEURO_ADAMW && c->activation &&
         c->activation_derivative && c->output_activation && c->output_activation_derivative && c->decay < 1.0;
}

static void neuro_zero_network(neuro_network *n) {
  if(n) memset(n, 0, sizeof(*n));
}

static void neuro_free_layer(neuro_layer *layer) {
  if(!layer) return;

  free(layer->weights);
  free(layer->biases);
  free(layer->outputs);
  free(layer->preactivations);
  free(layer->deltas);
  free(layer->weights_m);
  free(layer->weights_v);
  free(layer->biases_m);
  free(layer->biases_v);
  free(layer->weights_g);
  free(layer->biases_g);

  memset(layer, 0, sizeof(*layer));
}

static void neuro_shuffle(int *indices, int count) {
  int i;

  for(i = count - 1; i > 0; i--) {
    int j = rand() % (i + 1);
    int temp = indices[i];

    indices[i] = indices[j];
    indices[j] = temp;
  }
}

/* ==================== INITIALISATION ==================== */

int neuro_init(neuro_network *n, neuro_config config) {
  int i;
  size_t output_weight_count;
  if(!n || !neuro_valid_config(&config)) return 0;
  neuro_zero_network(n);
  n->config = config;
  n->hidden = calloc((size_t)config.layers, sizeof(neuro_layer));
  if(!n->hidden) goto fail;
  for(i = 0; i < config.layers; i++) {
    size_t weight_count, j;
    double limit;
    neuro_layer *layer = &n->hidden[i];
    layer->inputs = (i == 0) ? config.inputs : config.neurons;
    layer->neurons = config.neurons;
    weight_count = (size_t)layer->inputs * (size_t)layer->neurons;
    layer->weights = malloc(weight_count * sizeof(double));
    layer->biases = calloc((size_t)config.neurons, sizeof(double));
    layer->outputs = calloc((size_t)config.neurons, sizeof(double));
    layer->preactivations = calloc((size_t)config.neurons, sizeof(double));
    layer->deltas = calloc((size_t)config.neurons, sizeof(double));
    layer->weights_m = calloc(weight_count, sizeof(double));
    layer->weights_v = calloc(weight_count, sizeof(double));
    layer->biases_m = calloc((size_t)config.neurons, sizeof(double));
    layer->biases_v = calloc((size_t)config.neurons, sizeof(double));
    layer->weights_g = calloc(weight_count, sizeof(double));
    layer->biases_g = calloc((size_t)config.neurons, sizeof(double));
    if(!layer->weights || !layer->biases || !layer->outputs || !layer->preactivations || !layer->deltas ||
       !layer->weights_m || !layer->weights_v || !layer->biases_m || !layer->biases_v || !layer->weights_g ||
       !layer->biases_g) goto fail;
    limit = sqrt(6.0 / (double)(layer->inputs + layer->neurons));
    for(j = 0; j < weight_count; j++) layer->weights[j] = neuro_random(-limit, limit);
  }
  output_weight_count = (size_t)config.neurons * (size_t)config.outputs;
  n->output_weights = malloc(output_weight_count * sizeof(double));
  n->output_biases = calloc((size_t)config.outputs, sizeof(double));
  n->output_values = calloc((size_t)config.outputs, sizeof(double));
  n->output_deltas = calloc((size_t)config.outputs, sizeof(double));
  n->input_buffer = calloc((size_t)config.inputs, sizeof(double));
  n->output_preactivations = calloc((size_t)config.outputs, sizeof(double));
  n->output_weights_m = calloc(output_weight_count, sizeof(double));
  n->output_weights_v = calloc(output_weight_count, sizeof(double));
  n->output_biases_m = calloc((size_t)config.outputs, sizeof(double));
  n->output_biases_v = calloc((size_t)config.outputs, sizeof(double));
  n->output_weights_g = calloc(output_weight_count, sizeof(double));
  n->output_biases_g = calloc((size_t)config.outputs, sizeof(double));
  if(!n->output_weights || !n->output_biases || !n->output_values || !n->output_deltas || !n->input_buffer ||
     !n->output_preactivations || !n->output_weights_m || !n->output_weights_v || !n->output_biases_m ||
     !n->output_biases_v || !n->output_weights_g || !n->output_biases_g) goto fail;
  {
    size_t i;
    double limit = sqrt(6.0 / (double)(config.neurons + config.outputs));
    for(i = 0; i < output_weight_count; i++) n->output_weights[i] = neuro_random(-limit, limit);
  }
  return 1;

fail:
  neuro_free(n);
  return 0;
}

/* ==================== FREE ==================== */

void neuro_free(neuro_network *n) {
  int i;

  if(!n) return;
  if(n->hidden) for(i = 0; i < n->config.layers; i++) neuro_free_layer(&n->hidden[i]);

  free(n->hidden);
  free(n->output_weights);
  free(n->output_biases);
  free(n->output_values);
  free(n->output_deltas);
  free(n->input_buffer);
  free(n->output_preactivations);
  free(n->output_weights_m);
  free(n->output_weights_v);
  free(n->output_biases_m);
  free(n->output_biases_v);
  free(n->output_weights_g);
  free(n->output_biases_g);

  neuro_zero_network(n);
}

/* ==================== FORWARD PASS ==================== */

static int neuro_forward(neuro_network *n, const double *input, double *output) {
  int l, j, k;
  neuro_layer *last;

  if(!n || !input || !output) return 0;
  const double *previous = input;
  for(l = 0; l < n->config.layers; l++) {
    neuro_layer *layer = &n->hidden[l];
    for(j = 0; j < layer->neurons; j++) {
      double z = layer->biases[j];
      for(k = 0; k < layer->inputs; k++) z += layer->weights[(size_t)j * layer->inputs + k] * previous[k];
      layer->preactivations[j] = z;
      layer->outputs[j] = n->config.activation(z);
    }
    previous = layer->outputs;
  }

  /* Output layer */
  last = &n->hidden[n->config.layers - 1];

  for(j = 0; j < n->config.outputs; j++) {
    double value = n->output_biases[j];

    for(k = 0; k < n->config.neurons; k++) value += n->output_weights[(size_t)j * n->config.neurons + k] *
                                                    last->outputs[k];

    n->output_preactivations[j] = value;
    n->output_values[j] = n->config.output_activation(value);
    output[j] = n->output_values[j];
  }

  return 1;
}

int neuro_predict(neuro_network *n, const double *input, double *output) {
  return neuro_forward(n, input, output);
}

/* ==================== BACKPROPAGATION ==================== */

#define NEURO_ADAM_BETA1 0.9
#define NEURO_ADAM_BETA2 0.999
#define NEURO_ADAM_EPSILON 1e-8

static void neuro_update_parameter(double *parameter, double gradient, double *m, double *v, double beta1_correction, double beta2_correction, double rate, double weight_decay) {
  double m_hat, v_hat;

  *m = NEURO_ADAM_BETA1 * *m + (1.0 - NEURO_ADAM_BETA1) * gradient;
  *v = NEURO_ADAM_BETA2 * *v + (1.0 - NEURO_ADAM_BETA2) * gradient * gradient;

  /* Bias correction */
  m_hat = *m / beta1_correction;
  v_hat = *v / beta2_correction;

  /* AdamW: decoupled weight decay */
  *parameter -= rate * (m_hat / (sqrt(v_hat) + NEURO_ADAM_EPSILON) + weight_decay * *parameter);
}

static void neuro_backpropagate(neuro_network *n, const double *input, const double *expected) {
  int layers = n->config.layers, neurons = n->config.neurons, outputs = n->config.outputs, j, l, k;
  neuro_layer *last = &n->hidden[layers - 1];

  /* Output layer deltas */
  for(j = 0; j < outputs; j++)
    n->output_deltas[j] = (n->output_values[j] - expected[j]) *
                          n->config.output_activation_derivative(n->output_preactivations[j]);

  /* Hidden layer deltas */
  for(l = layers - 1; l >= 0; l--) {
    neuro_layer *layer = &n->hidden[l];
    for(j = 0; j < neurons; j++) {
      double error = 0.0;
      if(l == layers - 1) for(k = 0; k < outputs; k++)
        error += n->output_weights[(size_t)k * neurons + j] * n->output_deltas[k];
      else {
        neuro_layer *next = &n->hidden[l + 1];
        for(k = 0; k < neurons; k++) error += next->weights[(size_t)k * neurons + j] * next->deltas[k];
      }
      layer->deltas[j] = error * n->config.activation_derivative(layer->preactivations[j]);
    }
  }

  for(j = 0; j < outputs; j++) {
    for(k = 0; k < neurons; k++)
      n->output_weights_g[(size_t)j * neurons + k] += n->output_deltas[j] * last->outputs[k];
    n->output_biases_g[j] += n->output_deltas[j];
  }

  for(l = 0; l < layers; l++) {
    neuro_layer *layer = &n->hidden[l];
    const double *previous = (l == 0) ? input : n->hidden[l - 1].outputs;

    for(j = 0; j < neurons; j++) {
      for(k = 0; k < layer->inputs; k++)
        layer->weights_g[(size_t)j * layer->inputs + k] += layer->deltas[j] * previous[k];
      layer->biases_g[j] += layer->deltas[j];
    }
  }
}

static void neuro_apply_array(neuro_network *n, double *p, double *g, double *m, double *v, size_t count, double scale,
                              double c1, double c2, double wd) {
  size_t i;
  for(i = 0; i < count; i++) {
    if(n->config.optimiser == NEURO_SGD) p[i] -= n->config.rate * g[i] * scale;
    else neuro_update_parameter(&p[i], g[i] * scale, &m[i], &v[i], c1, c2, n->config.rate, wd);
    g[i] = 0.0;
  }
}

static void neuro_apply_gradients(neuro_network *n, int batch_count) {
  double scale = 1.0 / batch_count, c1 = 1.0, c2 = 1.0, wd;
  size_t outputs = (size_t)n->config.outputs, count = (size_t)n->config.neurons * outputs;
  int l;

  if(n->config.optimiser != NEURO_SGD) {
    n->optimiser_step++;
    c1 = 1.0 - pow(NEURO_ADAM_BETA1, (double)n->optimiser_step);
    c2 = 1.0 - pow(NEURO_ADAM_BETA2, (double)n->optimiser_step);
  }

  wd = n->config.optimiser == NEURO_ADAMW ? n->config.weight_decay : 0.0;

  neuro_apply_array(n, n->output_weights, n->output_weights_g, n->output_weights_m, n->output_weights_v, count, scale,
                    c1, c2, wd);
  neuro_apply_array(n, n->output_biases, n->output_biases_g, n->output_biases_m, n->output_biases_v, outputs, scale,
                    c1, c2, 0.0);

  for(l = 0; l < n->config.layers; l++) {
    neuro_layer *layer = &n->hidden[l];
    size_t neurons = (size_t)layer->neurons;

    neuro_apply_array(n, layer->weights, layer->weights_g, layer->weights_m, layer->weights_v,
                      (size_t)layer->inputs * neurons, scale, c1, c2, wd);
    neuro_apply_array(n, layer->biases, layer->biases_g, layer->biases_m, layer->biases_v, neurons, scale, c1, c2,
                      0.0);
  }
}

/* ==================== BATCH TRAINING ==================== */

int neuro_train(neuro_network *n, const double *inputs, const double *expected_outputs, int samples, int epochs,
                int batch_size, neuro_log_fn log_function) {
  int input_count, output_count, epoch, s, j, *indices;
  if(!n || !inputs || !expected_outputs || samples <= 0 || epochs <= 0 || batch_size <= 0) return 0;
  input_count = n->config.inputs;
  output_count = n->config.outputs;
  indices = malloc((size_t)samples * sizeof(int));
  if(!indices) return 0;
  for(s = 0; s < samples; s++) indices[s] = s;
  for(epoch = 0; epoch < epochs; epoch++) {
    double total_loss = 0.0;
    double total_error = 0.0;
    neuro_shuffle(indices, samples);
    for(s = 0; s < samples; s++) {
      int index = indices[s];
      const double *input = inputs + (size_t)index * input_count;
      const double *expected = expected_outputs + (size_t)index * output_count;
      neuro_forward(n, input, n->output_values);
      for(j = 0; j < output_count; j++) {
        double error = n->output_values[j] - expected[j];
        total_loss += error * error;
        total_error += fabs(error);
      }
      neuro_backpropagate(n, input, expected);
      if((s + 1) % batch_size == 0 || s == samples - 1) neuro_apply_gradients(n, s % batch_size + 1);
    }
    if(log_function) if(!log_function(n, epoch, epochs, total_loss / ((double)samples * output_count), n->config.rate,
                                      total_error / ((double)samples * output_count))) {
      free(indices);
      return 0;
    }
    n->config.rate *= (1.0 - n->config.decay);
    if(n->config.rate < 1e-12) break;
  }
  free(indices);
  return 1;
}

int neuro_trainInfinite(neuro_network *n, const double *inputs, const double *expected_outputs, int samples,
                        int batch_size, neuro_log_fn log_function) {
  int input_count, output_count, epoch, s, j, *indices;
  if(!n || !inputs || !expected_outputs || samples <= 0 || batch_size <= 0) return 0;
  input_count = n->config.inputs;
  output_count = n->config.outputs;
  indices = malloc((size_t)samples * sizeof(int));
  if(!indices) return 0;
  for(s = 0; s < samples; s++) indices[s] = s;
  for(epoch = 0;; epoch++) {
    double total_loss = 0.0;
    double total_error = 0.0;
    neuro_shuffle(indices, samples);
    for(s = 0; s < samples; s++) {
      int index = indices[s];
      const double *input = inputs + (size_t)index * input_count;
      const double *expected = expected_outputs + (size_t)index * output_count;
      neuro_forward(n, input, n->output_values);
      for(j = 0; j < output_count; j++) {
        double error = n->output_values[j] - expected[j];
        total_loss += error * error;
        total_error += fabs(error);
      }
      neuro_backpropagate(n, input, expected);
      if((s + 1) % batch_size == 0 || s == samples - 1) neuro_apply_gradients(n, s % batch_size + 1);
    }
    if(log_function) if(!log_function(n, epoch, 0, total_loss / ((double)samples * output_count), n->config.rate,
                        total_error / ((double)samples * output_count))) {
      free(indices);
      return 0;
    }
    n->config.rate *= (1.0 - n->config.decay);
    if(n->config.rate < 1e-12) break;
  }
  free(indices);
  return 1;
}

/* ==================== SAVE / LOAD ==================== */

static int neuro_write_array(FILE *file, const double *array, size_t count) {
  return fwrite(array, sizeof(double), count, file) == count;
}

static int neuro_read_array(FILE *file, double *array, size_t count) {
  return fread(array, sizeof(double), count, file) == count;
}

int neuro_save(const neuro_network *n, const char *path) {
  FILE *file;
  static const unsigned char magic[4] = {'N', 'E', 'U', 'R'};
  uint32_t version = NEURO_VERSION;
  uint64_t optimiser_step;
  int optimiser, success, l;
  size_t output_weights;

  if(!n || !path || !n->hidden) return 0;

  file = fopen(path, "wb");
  if(!file) return 0;

  optimiser = (int)n->config.optimiser;
  optimiser_step = (uint64_t)n->optimiser_step;

  /* Header and configuration */
  success = fwrite(magic, 1, sizeof(magic), file) == sizeof(magic) &&
            fwrite(&version, sizeof(version), 1, file) == 1 &&
            fwrite(&n->config.neurons, sizeof(int), 1, file) == 1 &&
            fwrite(&n->config.layers, sizeof(int), 1, file) == 1 &&
            fwrite(&n->config.inputs, sizeof(int), 1, file) == 1 &&
            fwrite(&n->config.outputs, sizeof(int), 1, file) == 1 &&
            fwrite(&n->config.rate, sizeof(double), 1, file) == 1 &&
            fwrite(&n->config.decay, sizeof(double), 1, file) == 1 &&
            fwrite(&n->config.weight_decay, sizeof(double), 1, file) == 1 &&
            fwrite(&optimiser, sizeof(int), 1, file) == 1 &&
            fwrite(&optimiser_step, sizeof(uint64_t), 1, file) == 1;

  /* Hidden layers */
  for(l = 0; success && l < n->config.layers; l++) {
    const neuro_layer *layer = &n->hidden[l];
    size_t weights = (size_t)layer->inputs * (size_t)layer->neurons;

    success = neuro_write_array(file, layer->weights, weights) &&
              neuro_write_array(file, layer->biases, (size_t)layer->neurons) &&
              neuro_write_array(file, layer->weights_m, weights) &&
              neuro_write_array(file, layer->weights_v, weights) &&
              neuro_write_array(file, layer->biases_m, (size_t)layer->neurons) &&
              neuro_write_array(file, layer->biases_v, (size_t)layer->neurons);
  }

  /* Output layer */
  output_weights = (size_t)n->config.neurons * (size_t)n->config.outputs;

  if(success) success = neuro_write_array(file, n->output_weights, output_weights) &&
                        neuro_write_array(file, n->output_biases, (size_t)n->config.outputs) &&
                        neuro_write_array(file, n->output_weights_m, output_weights) &&
                        neuro_write_array(file, n->output_weights_v, output_weights) &&
                        neuro_write_array(file, n->output_biases_m, (size_t)n->config.outputs) &&
                        neuro_write_array(file, n->output_biases_v, (size_t)n->config.outputs);

  if(fclose(file) != 0) success = 0;

  return success;
}

int neuro_load(neuro_network *n, const char *path, neuro_activation_fn activation,
               neuro_derivative_fn activation_derivative, neuro_activation_fn output_activation,
               neuro_derivative_fn output_activation_derivative) {
  FILE *file;
  unsigned char magic[4];
  uint32_t version;
  uint64_t optimiser_step;
  int optimiser;
  neuro_config config;
  neuro_network loaded;
  int success = 0, l;

  if(!n || !path || !activation || !activation_derivative || !output_activation ||
     !output_activation_derivative) return 0;

  neuro_zero_network(&loaded);
  memset(&config, 0, sizeof(config));

  file = fopen(path, "rb");
  if(!file) return 0;

  /* Read header */
  if(fread(magic, 1, sizeof(magic), file) != sizeof(magic) || memcmp(magic, "NEUR", 4) != 0 ||
     fread(&version, sizeof(version), 1, file) != 1 || version != NEURO_VERSION) goto done;

  /* Read configuration */
  if(fread(&config.neurons, sizeof(int), 1, file) != 1 ||
     fread(&config.layers, sizeof(int), 1, file) != 1 ||
     fread(&config.inputs, sizeof(int), 1, file) != 1 ||
     fread(&config.outputs, sizeof(int), 1, file) != 1 ||
     fread(&config.rate, sizeof(double), 1, file) != 1 ||
     fread(&config.decay, sizeof(double), 1, file) != 1 ||
     fread(&config.weight_decay, sizeof(double), 1, file) != 1 ||
     fread(&optimiser, sizeof(int), 1, file) != 1 ||
     fread(&optimiser_step, sizeof(uint64_t), 1, file) != 1)
    goto done;

  if(optimiser < NEURO_SGD || optimiser > NEURO_ADAMW) goto done;
  config.optimiser = (neuro_optimiser)optimiser;
  config.activation = activation;
  config.activation_derivative = activation_derivative;
  config.output_activation = output_activation;
  config.output_activation_derivative = output_activation_derivative;

  /* Validate configuration */
  if(!neuro_valid_config(&config) || !isfinite(config.rate) || !isfinite(config.decay) ||
     !isfinite(config.weight_decay) || config.decay >= 1.0 || config.layers > 10000 || config.neurons > 100000 ||
     config.inputs > 100000 || config.outputs > 100000 || optimiser_step > (uint64_t)SIZE_MAX) goto done;

  /* Prevent allocation-size overflow */
  if((size_t)config.inputs > (size_t)-1 / (size_t)config.neurons / sizeof(double) ||
     (size_t)config.neurons > (size_t)-1 / (size_t)config.neurons / sizeof(double) ||
     (size_t)config.neurons > (size_t)-1 / (size_t)config.outputs / sizeof(double)) goto done;

  /* Initialise temporary network */
  if(!neuro_init(&loaded, config)) goto done;

  loaded.optimiser_step = (size_t)optimiser_step;

  /* Read hidden layers */
  for(l = 0; l < config.layers; l++) {
    neuro_layer *layer = &loaded.hidden[l];
    size_t weights = (size_t)layer->inputs * (size_t)layer->neurons;

    if(!neuro_read_array(file, layer->weights, weights) ||
       !neuro_read_array(file, layer->biases, (size_t)layer->neurons) ||
       !neuro_read_array(file, layer->weights_m, weights) ||
       !neuro_read_array(file, layer->weights_v, weights) ||
       !neuro_read_array(file, layer->biases_m, (size_t)layer->neurons) ||
       !neuro_read_array(file, layer->biases_v, (size_t)layer->neurons)) goto done;
  }

  /* Read output layer */
  {
    size_t weights = (size_t)config.neurons * (size_t)config.outputs;

    if(!neuro_read_array(file, loaded.output_weights, weights) ||
       !neuro_read_array(file, loaded.output_biases, (size_t)config.outputs) ||
       !neuro_read_array(file, loaded.output_weights_m, weights) ||
       !neuro_read_array(file, loaded.output_weights_v, weights) ||
       !neuro_read_array(file, loaded.output_biases_m, (size_t)config.outputs) ||
       !neuro_read_array(file, loaded.output_biases_v, (size_t)config.outputs)) goto done;
  }

  /* Reject truncated or unexpected trailing data */
  if(fgetc(file) != EOF || ferror(file)) goto done;

  if(fclose(file) != 0) {
    file = NULL;
    goto cleanup;
  }

  file = NULL;

  /* Replace destination network */
  neuro_free(n);
  *n = loaded;
  neuro_zero_network(&loaded);

  success = 1;
  goto cleanup;

done:
  fclose(file);

cleanup:
  neuro_free(&loaded);
  return success;
}

/* ==================== ACTIVATIONS ==================== */

#define NEURO_ELU_ALPHA 1.0
#define NEURO_SELU_ALPHA 1.6732632423543772
#define NEURO_SELU_LAMBDA 1.0507009873554805
#define NEURO_GELU_C 0.7978845608028654
#define NEURO_GELU_K 0.044715
#define NEURO_LEAKYRELU_ALPHA 0.01

double neuro_linear(double x) {
  return x;
}
double neuro_linear_derivative(double x) {
  (void)x;
  return 1;
}

double neuro_relu(double x) {
  return x > 0.0 ? x : 0.0;
}
double neuro_relu_derivative(double x) {
  return x > 0.0 ? 1.0 : 0.0;
}

double neuro_leakyrelu(double x) {
  return x > 0.0 ? x : NEURO_LEAKYRELU_ALPHA * x;
}
double neuro_leakyrelu_derivative(double x) {
  return x > 0.0 ? 1.0 : NEURO_LEAKYRELU_ALPHA;
}

double neuro_sigmoid(double x) {
  if(x >= 0) return 1.0 / (1.0 + exp(-x));
  double e = exp(x);
  return e / (1.0 + e);
}
double neuro_sigmoid_derivative(double x) {
  double y = neuro_sigmoid(x);
  return y * (1.0 - y);
}

double neuro_tanh(double x) {
  return tanh(x);
}
double neuro_tanh_derivative(double x) {
  double y = tanh(x);
  return 1.0 - y * y;
}

double neuro_softsign(double x) {
  return x / (1.0 + fabs(x));
}
double neuro_softsign_derivative(double x) {
  double d = 1.0 + fabs(x);
  return 1.0 / (d * d);
}

double neuro_elu(double x) {
  return x > 0.0 ? x : NEURO_ELU_ALPHA * expm1(x);
}
double neuro_elu_derivative(double x) {
  return x > 0.0 ? 1.0 : NEURO_ELU_ALPHA * exp(x);
}

double neuro_selu(double x) {
  return NEURO_SELU_LAMBDA * (x > 0.0 ? x : NEURO_SELU_ALPHA * expm1(x));
}
double neuro_selu_derivative(double x) {
  return NEURO_SELU_LAMBDA * (x > 0.0 ? 1.0 : NEURO_SELU_ALPHA * exp(x));
}

double neuro_gelu(double x) {
  double x3 = x * x * x;
  double u = NEURO_GELU_C * (x + NEURO_GELU_K * x3);
  return 0.5 * x * (1.0 + tanh(u));
}
double neuro_gelu_derivative(double x) {
  double x2 = x * x;
  double u = NEURO_GELU_C * (x + NEURO_GELU_K * x2 * x);
  double t = tanh(u);
  double du = NEURO_GELU_C * (1.0 + 3.0 * NEURO_GELU_K * x2);
  return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du;
}

double neuro_silu(double x) {
  return x * neuro_sigmoid(x);
}
double neuro_silu_derivative(double x) {
  double s = neuro_sigmoid(x);
  return s + x * s * (1.0 - s);
}

double neuro_mish(double x) {
  return x * tanh(fmax(x, 0) + log1p(exp(-fabs(x))));
}
double neuro_mish_derivative(double x) {
  double t = tanh(fmax(x, 0.0) + log1p(exp(-fabs(x))));
  return t + x * (1.0 - t * t) * neuro_sigmoid(x);
}

#endif /* NEURO_IMPLEMENTATION */

#endif /* NEURO_H */
