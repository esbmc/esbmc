// https://github.com/esbmc/esbmc/issues/13723
#include <pthread.h>
#include <stdio.h>
#include <string.h>

char shared[8] = "ab";

void *writer(void *arg)
{
  char c = shared[0];
  return NULL;
}

int main(void)
{
  char local[8] = "xy";
  pthread_t thread;
  pthread_create(&thread, NULL, writer, NULL);
  snprintf(shared, 0, "x");
  pthread_join(thread, NULL);
  return 0;
}
