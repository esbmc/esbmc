/* With --deadlock-check, t's abort() ends the process, so main never gets
   past the join to its assertion. */
#include <pthread.h>
#include <assert.h>
#include <stdlib.h>
int x;
void *t(void *a)
{
  x = 1;
  abort();
}
int main(void)
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  pthread_join(a, 0);
  assert(x == 0);
  return 0;
}
