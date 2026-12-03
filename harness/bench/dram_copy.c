#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum mode { MODE_COPY, MODE_READ, MODE_WRITE };

struct job {
  enum mode mode;
  size_t bytes;
  int passes;
  uint64_t sink;
  pthread_barrier_t *start;
};

static double now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void *run(void *arg) {
  struct job *job = arg;
  char *source = aligned_alloc(4096, job->bytes);
  char *target = aligned_alloc(4096, job->bytes);
  memset(source, 1, job->bytes);
  memset(target, 2, job->bytes);
  uint64_t sum = 0;
  pthread_barrier_wait(job->start);
  for (int pass = 0; pass < job->passes; pass++) {
    if (job->mode == MODE_COPY) {
      memcpy(target, source, job->bytes);
    } else if (job->mode == MODE_WRITE) {
      memset(target, pass, job->bytes);
    } else {
      const uint64_t *words = (const uint64_t *)source;
      uint64_t local = 0;
      for (size_t i = 0; i < job->bytes / 8; i++) local += words[i];
      sum += local;
    }
  }
  pthread_barrier_wait(job->start);
  job->sink = sum + (uint8_t)target[job->bytes / 2];
  free(source);
  free(target);
  return NULL;
}

int main(int argc, char **argv) {
  if (argc != 5) {
    fprintf(stderr, "usage: %s copy|read|write threads mib_per_thread passes\n", argv[0]);
    return 2;
  }
  enum mode mode = !strcmp(argv[1], "copy") ? MODE_COPY : !strcmp(argv[1], "read") ? MODE_READ : MODE_WRITE;
  int threads = atoi(argv[2]);
  size_t bytes = (size_t)atol(argv[3]) << 20;
  int passes = atoi(argv[4]);
  pthread_barrier_t start;
  pthread_barrier_init(&start, NULL, threads + 1);
  pthread_t *ids = calloc(threads, sizeof *ids);
  struct job *jobs = calloc(threads, sizeof *jobs);
  for (int t = 0; t < threads; t++) {
    jobs[t] = (struct job){mode, bytes, passes, 0, &start};
    pthread_create(&ids[t], NULL, run, &jobs[t]);
  }
  pthread_barrier_wait(&start);
  double begin = now();
  pthread_barrier_wait(&start);
  double elapsed = now() - begin;
  for (int t = 0; t < threads; t++) pthread_join(ids[t], NULL);
  double moved = (double)bytes * passes * threads;
  printf("%s threads=%d mib_per_thread=%zu passes=%d seconds=%.4f gb_per_s=%.2f\n", argv[1], threads, bytes >> 20, passes, elapsed, moved / elapsed / 1e9);
  return 0;
}
