// #12413: the correctness witness of a threaded program stays at format 2.1.
#include <assert.h>
#include <pthread.h>

int __VERIFIER_nondet_int(void);

void *t(void *arg)
{
  int x = __VERIFIER_nondet_int();
  if (x != 42)
    assert(x != 42);
  return 0;
}

int main(void)
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  return 0;
}
