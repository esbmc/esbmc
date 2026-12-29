#include <assert.h>
#include <pthread.h>
#include <string.h>

int g;
int done;

void *worker(void *arg)
{
  int x;
  memmove(&x, &done, sizeof(int));
  if (x != 0)
    g = 1;
  return 0;
}

int main()
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  done = 5;
  done = 0;
  assert(g == 0);
  return 0;
}
