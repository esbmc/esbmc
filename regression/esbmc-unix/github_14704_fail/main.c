#include <pthread.h>

_Bool nondet_bool(void);
int turn = 0, hits = 0;

void *worker(void *arg)
{
  turn = 1;
  if (turn == 2)
    hits = 1;
  return 0;
}

int main(void)
{
  pthread_t t;
  int i = 0, s = 0;
  pthread_create(&t, 0, worker, 0);
  if (turn == 1)
    turn = 2;
  pthread_join(t, 0);
  __ESBMC_assert(hits == 0, "no hit");

  __ESBMC_loop_invariant(i >= 0);
  while (i < 3)
  {
    s++;
    i++;
  }
  if (nondet_bool())
    __ESBMC_assert(s == 3, "s is 3");
  return 0;
}
