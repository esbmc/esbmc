/* --smt-symex-assert must not leave a reachable claim looking vacuous. */
#include <pthread.h>

int nondet_int();
int x;

void *task(void *arg)
{
  x = 1;
  return NULL;
}

int main()
{
  pthread_t th;
  pthread_create(&th, NULL, task, NULL);
  int y = nondet_int();
  __ESBMC_assume(y >= 0);
  if (x == 1)
    __ESBMC_assume(y < 0);
  __ESBMC_assert(y >= 0, "late");
  pthread_join(th, NULL);
}
