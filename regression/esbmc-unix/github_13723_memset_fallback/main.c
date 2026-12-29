// https://github.com/esbmc/esbmc/issues/13723
#include <pthread.h>
#include <stdio.h>
#include <string.h>

// Symex sets a struct with a loop over its bytes, which must not race with the
// memset call that runs it.
struct
{
  int a;
  char b[3];
  double d;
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
  memset(&shared, 0, sizeof shared);
  pthread_join(thread, NULL);
  return 0;
}
