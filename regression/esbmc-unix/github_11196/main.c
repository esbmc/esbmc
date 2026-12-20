/* #11196: --partial-order with --smt-symex-guard dropped the memory-model constraints */
#include <pthread.h>
#include <stdatomic.h>
atomic_int flag0, flag1, turn;
int x;
void check(int c)
{
  if (!c)
    __ESBMC_assert(0, "unreachable");
}
void *t0(void *arg)
{
  flag0 = 1;
  turn = 1;
  while (flag1 == 1 && turn == 1)
  {
  }
  x = 0;
  check(x <= 0);
  flag0 = 0;
  return 0;
}
void *t1(void *arg)
{
  flag1 = 1;
  turn = 0;
  while (flag0 == 1 && turn == 0)
  {
  }
  x = 1;
  check(x >= 1);
  flag1 = 0;
  return 0;
}
int main(void)
{
  pthread_t a, b;
  pthread_create(&a, 0, t0, 0);
  pthread_create(&b, 0, t1, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  return 0;
}
