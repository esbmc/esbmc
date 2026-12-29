#include <assert.h>
#include <pthread.h>

int x;

void *inner(void *arg)
{
  return 0;
}

void *outer(void *arg)
{
  pthread_t id;
  pthread_create(&id, 0, inner, 0);
  pthread_join(id, 0);
  x = 1;
  return 0;
}

int main()
{
  pthread_t id;
  void *result;
  pthread_create(&id, 0, outer, 0);
  pthread_cancel(id);
  pthread_join(id, &result);
  assert(x == 1 || result == PTHREAD_CANCELED);
  return 0;
}
