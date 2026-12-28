// #12413: only `thread_id: any` needs format 2.4, which CPAchecker cannot parse.
#include <assert.h>
#include <pthread.h>

int __VERIFIER_nondet_int(void);

void *t(void *arg)
{
  int x = __VERIFIER_nondet_int();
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
