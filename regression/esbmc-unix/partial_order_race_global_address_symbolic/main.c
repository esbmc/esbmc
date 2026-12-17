/* #10990: a pointer to an element at a symbolic index names that element. */
#include <pthread.h>
int nondet_int();
int a[4];
void *t(void *arg)
{
  a[3] = 1;
  return 0;
}
int main()
{
  pthread_t id;
  int i = nondet_int();
  __ESBMC_assume(i >= 0 && i < 3);
  int *p = &a[i];
  pthread_create(&id, 0, t, 0);
  *p = 5;
  pthread_join(id, 0);
  return 0;
}
