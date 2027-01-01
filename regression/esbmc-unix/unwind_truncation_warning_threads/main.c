/* The bound cuts the loop before the first context switch, and the run must
   still say so at the end. */
#include <pthread.h>
int nondet_int(void);
int y;
void *t(void *a)
{
  y = 1;
  return 0;
}
int main(void)
{
  int n = nondet_int();
  for (int i = 0; i < n; i++)
    __ESBMC_assert(i != 2, "i is not 2");
  pthread_t p;
  pthread_create(&p, 0, t, 0);
  y = 2;
  return 0;
}
