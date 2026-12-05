/* #10990: main checks an access against the size of an object that a
 * thread, which symex runs after main, allocates. */
#include <pthread.h>
#include <stdlib.h>
int *p;
unsigned n;
unsigned nondet_uint(void);
void *t(void *arg)
{
  int *q = malloc(n * sizeof(int));
  if (!q)
    return 0;
  p = q;
  return 0;
}
int main(void)
{
  pthread_t id;
  n = nondet_uint();
  __ESBMC_assume(n >= 2 && n < 4);
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  if (p)
    p[1] = 2;
  return 0;
}
