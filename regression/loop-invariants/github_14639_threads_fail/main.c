/* #14639: the first interleaving violates the claim only in the abstraction, a
   later one in the program. */
#include <pthread.h>
int s, flag;
void *t(void *a)
{
  flag = 1;
  return 0;
}
int main(void)
{
  pthread_t p;
  int i = 0;
  pthread_create(&p, 0, t, 0);
  if (flag == 1)
  {
    __ESBMC_loop_invariant(i >= 0);
    while (i < 3)
    {
      s++;
      i++;
    }
  }
  else
    s = 7;
  __ESBMC_assert(s == 3, "s is 3");
  pthread_join(p, 0);
  return 0;
}
