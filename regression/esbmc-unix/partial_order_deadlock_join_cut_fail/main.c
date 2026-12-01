/* With --deadlock-check, only the unwinding assertion fails: main does not
   join t1 on the path cut at the bound. */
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
