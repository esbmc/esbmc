/* A claim that no interleaving reaches stays vacuous (see github_11330). */
#include <pthread.h>

int nondet_int(void);

void *task(void *arg)
{
  int x = nondet_int();
  __ESBMC_assume(x > 5);
  __ESBMC_assume(x < 3);
  __ESBMC_assert(x == 2, "unreachable");
  return NULL;
}

int main()
{
  pthread_t th;
  pthread_create(&th, NULL, task, NULL);
  pthread_join(th, NULL);
}
