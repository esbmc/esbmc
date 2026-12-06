/* An execution in which t halts at its assumption does not end, so it
 * does not leak p. */
#include <pthread.h>
#include <stdlib.h>
int nondet_int(void);
void *t(void *arg)
{
  int c = nondet_int();
  if (c)
    free(arg);
  __ESBMC_assume(c);
  return 0;
}
int main(void)
{
  pthread_t id;
  int *p = malloc(sizeof(int));
  if (!p)
    return 0;
  pthread_create(&id, 0, t, p);
  return 0;
}
