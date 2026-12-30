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
  char local[8] = "xy";
  pthread_t thread;
  pthread_create(&thread, NULL, writer, NULL);
  printf("%s %.0s %p", local, shared, shared);
  pthread_join(thread, NULL);
  return 0;
}
