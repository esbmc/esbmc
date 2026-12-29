#include <pthread.h>
#include <stdlib.h>

int a, b;

void *worker(void *arg)
{
  a = 1;
  return NULL;
}

int main()
{
  int **ps = malloc(2 * sizeof(int *));
  if (!ps)
    return 0;
  ps[0] = &a;
  ps[1] = &b;
  pthread_t t;
  pthread_create(&t, NULL, worker, NULL);
  int x = *ps[0];
  pthread_join(t, NULL);
  return 0;
}
