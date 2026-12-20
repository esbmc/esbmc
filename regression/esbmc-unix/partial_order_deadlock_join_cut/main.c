/* With --deadlock-check, a run that cuts t1's loop at the bound is not
   counted, so main never joins a thread stopped half way. */
#include <pthread.h>
#include <assert.h>
int x;
void *t1(void *a)
{
  for (int i = 0; i < 5; i++)
    x = x + 1;
  return 0;
}
int main(void)
{
  pthread_t a;
  pthread_create(&a, 0, t1, 0);
  pthread_join(a, 0);
  assert(x == 5);
  return 0;
}
