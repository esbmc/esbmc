// https://github.com/esbmc/esbmc/issues/13723
#include <pthread.h>
#include <stdio.h>
#include <string.h>

char shared[8] = "ab", other[8] = "xy";
int choose;

void *writer(void *arg)
{
  shared[0] = 'c';
  return NULL;
}

int main(void)
{
  pthread_t thread;
  pthread_create(&thread, NULL, writer, NULL);
  printf("%s", choose ? shared : other);
  pthread_join(thread, NULL);
  return 0;
}
