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
  printf("%d%% %*d %s", 1, 2, 3, shared);
  pthread_join(thread, NULL);
  return 0;
}
