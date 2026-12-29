// https://github.com/esbmc/esbmc/issues/13723
#include <pthread.h>
#include <stdio.h>
#include <string.h>

char shared[8] = "ab";

void *writer(void *arg)
{
  shared[0] = 'c';
  return NULL;
}

int main(void)
{
  pthread_t thread;
  pthread_create(&thread, NULL, writer, NULL);
  int n = snprintf(shared + 1, 4, "%p", shared);
  pthread_join(thread, NULL);
  return 0;
}
