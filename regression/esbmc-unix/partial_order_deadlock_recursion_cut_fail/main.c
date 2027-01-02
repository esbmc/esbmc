/* With --deadlock-check, only the recursion unwinding assertion fails: main
   does not join t1 on the path cut at the bound. */
#include <pthread.h>
#include <assert.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int x;
int rec(int n)
{
  if (n == 0)
    return 0;
  x = x + 1;
  return rec(n - 1) + 1;
}
void *t1(void *a)
{
  rec(5);
  return 0;
}
void *t3(void *a)
{
  pthread_mutex_lock(&m);
  return 0;
}
int main(void)
{
  pthread_t a, c;
  pthread_mutex_lock(&m);
  pthread_create(&a, 0, t1, 0);
  pthread_create(&c, 0, t3, 0);
  pthread_join(a, 0);
  assert(x == 5);
  return 0;
}
