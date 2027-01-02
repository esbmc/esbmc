#include <pthread.h>
#include <stdlib.h>

int x, y;

void *writer(void *arg)
{
  x = 1;
  y = x;
  return NULL;
}

int main(void)
{
  pthread_t thread;
  pthread_create(&thread, NULL, writer, NULL);
  char *p = malloc(1);
  x = 2;
  y = 3;
  pthread_join(thread, NULL);
  return 0;
}
