// https://github.com/esbmc/esbmc/issues/13723
#include <pthread.h>
#include <stdio.h>
#include <string.h>

// Undefined, but not a race; clang only warns about it.
struct
{
  int a, b;
} shared;

void *writer(void *arg)
{
  (void)arg;
  return NULL;
}

int main(void)
{
  pthread_t thread;
  pthread_create(&thread, NULL, writer, NULL);
  printf("%s", shared);
  pthread_join(thread, NULL);
  return 0;
}
