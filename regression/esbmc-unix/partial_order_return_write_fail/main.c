#include <assert.h>
#include <pthread.h>

int g[2];

int one(void)
{
  return 1;
}

void *t(void *arg)
{
  g[0] = one();
  return 0;
}

int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  assert(g[0] == 0);
  return 0;
}
