/* With --deadlock-check, the cut of main's loop does not hide t's
   assertion, which a run reaches before main gets to the cut. */
#include <pthread.h>
#include <assert.h>
int x;
void *t(void *a)
{
  assert(0);
  return 0;
}
int main(void)
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  for (int i = 0; i < 5; i++)
    x = x + 1;
  return 0;
}
