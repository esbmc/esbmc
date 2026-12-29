// https://github.com/esbmc/esbmc/issues/13723
#include <pthread.h>
#include <stdio.h>
#include <string.h>

char a[2] = "a", b[2] = "b";
char *shared = a;

void *writer(void *arg)
{
  shared = b;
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
