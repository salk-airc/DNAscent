/* Time TF_SessionRun of the detect model on the GPU, configured exactly as DNAscent 4.2.1 model_load_gpu_twoInputs.
   Each call is one "read" of length L positions. Modes: same (L fixed), novel (L = L0 + i, a new shape every call),
   lengths (L read from stdin, one per line).
   Build (rsbuild container): gcc -O2 -o tfbench tfbench.c -I/app/DNAscent/tensorflow/include -L/app/DNAscent/tensorflow/lib -ltensorflow
   Run: tfbench <model_dir> <threads> <mode> <ncalls> <L0>   prints: call L ms */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "tensorflow/c/c_api.h"

static void dealloc(void *d, size_t n, void *a) { free(d); }

static TF_Tensor *tensor(int64_t *dims, int nd, size_t n, int kind) {
    float *v = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++)
        v[i] = kind == 0 ? (float)(rand() % 1025) : kind == 1 ? (float)(rand() % 257) : (float)(rand() % 2000) / 1000.f - 1.f;
    return TF_NewTensor(TF_FLOAT, dims, nd, v, n * sizeof(float), dealloc, NULL);
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }

int main(int argc, char **argv) {
    const char *dir = argv[1]; uint8_t threads = atoi(argv[2]); const char *mode = argv[3];
    int ncalls = atoi(argv[4]); int L0 = atoi(argv[5]);
    srand(1);
    TF_Status *st = TF_NewStatus();
    TF_SessionOptions *so = TF_NewSessionOptions();
    uint8_t buf[] = {0xa, 0x7, 0xa, 0x3, 0x43, 0x50, 0x55, 0x10, threads, 0xa, 0x7, 0xa, 0x3, 0x47, 0x50, 0x55, 0x10, 0x1, 0x10, 1, 0x28, threads, 0x32, 0x5, 0x20, 0x1, 0x2a, 0x1, '0', 0x38, 0x1};
    TF_SetConfig(so, buf, sizeof(buf), st);
    TF_Graph *g = TF_NewGraph();
    const char *tags = "serve";
    double t0 = now();
    TF_Session *s = TF_LoadSessionFromSavedModel(so, NULL, dir, &tags, 1, g, NULL, st);
    if (TF_GetCode(st) != TF_OK) { fprintf(stderr, "%s\n", TF_Message(st)); return 1; }
    fprintf(stderr, "load_ms %.0f\n", now() - t0);
    TF_Output in[3] = {{TF_GraphOperationByName(g, "serving_default_input_1"), 0},
                       {TF_GraphOperationByName(g, "serving_default_input_2"), 0},
                       {TF_GraphOperationByName(g, "serving_default_input_3"), 0}};
    TF_Output out = {TF_GraphOperationByName(g, "StatefulPartitionedCall"), 0};
    for (int i = 0; i < ncalls; i++) {
        int64_t L = L0;
        if (!strcmp(mode, "novel")) L = L0 + i;
        else if (!strcmp(mode, "lengths") && scanf("%ld", &L) != 1) break;
        int64_t d2[2] = {1, L}, d4[4] = {1, L, 20, 1};
        TF_Tensor *x[3] = {tensor(d2, 2, L, 0), tensor(d2, 2, L, 1), tensor(d4, 4, L * 20, 2)};
        TF_Tensor *y = NULL;
        double a = now();
        TF_SessionRun(s, NULL, in, x, 3, &out, &y, 1, NULL, 0, NULL, st);
        double ms = now() - a;
        if (TF_GetCode(st) != TF_OK) { fprintf(stderr, "%s\n", TF_Message(st)); return 1; }
        printf("%d\t%ld\t%.2f\n", i, L, ms);
        fflush(stdout);
        for (int k = 0; k < 3; k++) TF_DeleteTensor(x[k]);
        TF_DeleteTensor(y);
    }
    return 0;
}
