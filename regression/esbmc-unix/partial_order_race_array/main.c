/* #10990: accesses to distinct elements of an array do not race. */
#include <pthread.h>
int a[4];
int i;
void *t(void *arg)
{
  a[i] = 1;
  return 0;
}
int main()
{
  pthread_t id;
  i = nondet_int() % 4;
  if (i < 0) i = -i;
  pthread_create(&id, 0, t, 0);
  int j = nondet_int();
  __ESBMC_assume(j >= 0 && j < 4 && j != i);
  int v = a[j];
  pthread_join(id, 0);
  return 0;
}
