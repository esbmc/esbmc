#include <assert.h>
#include <pthread.h>

int a, b;
int *gp = &a;

int one(void)
{
  return 1;
}

void *t(void *arg)
{
  gp = &b;
  return 0;
}

int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  *gp = one();
  assert(a == 0 && b == 1);
  return 0;
}
