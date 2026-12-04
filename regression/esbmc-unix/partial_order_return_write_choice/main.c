#include <assert.h>
#include <pthread.h>

int a, b;
int nondet_int(void);

int one(void)
{
  return 1;
}

void *t(void *arg)
{
  int *p = nondet_int() ? &a : &b;
  *p = one();
  return 0;
}

int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  assert(a + b == 1);
  return 0;
}
