#include <pthread.h>

int x;

void *t(void *arg)
{
  x = 1;
  x = 2;
  return NULL;
}

int main()
{
  pthread_t th;
  pthread_create(&th, NULL, t, NULL);
  int v = x;
  __ESBMC_assert(v != 1, "saw one");
  __ESBMC_assert(v != 2, "saw two");
  pthread_join(th, NULL);
  return 0;
}
