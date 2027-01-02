#include <pthread.h>
#include <stddef.h>

int shared;

static int next(int value)
{
  return value + 1;
}

void *writer(void *arg)
{
  shared = 1;
  return NULL;
}

int main(void)
{
  int local = 1;
  int *p = &shared;
  pthread_t thread;
  pthread_create(&thread, NULL, writer, NULL);
  local = next(local + (p == &shared));
  pthread_join(thread, NULL);
  return next(*p) + local;
}
