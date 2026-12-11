#include <assert.h>
#include <pthread.h>
#include <stdlib.h>

int x;

void *worker(void *arg)
{
  x = 1;
  return NULL;
}

int main()
{
  pthread_t **ts = malloc(1 * sizeof(pthread_t *));
  pthread_t *t = malloc(sizeof(pthread_t));
  if (!ts || !t)
    return 0;
  ts[0] = t;
  pthread_create(t, NULL, worker, NULL);
  pthread_join(*ts[0], NULL);
  assert(x == 1);
  return 0;
}
