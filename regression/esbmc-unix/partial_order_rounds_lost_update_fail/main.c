/* Losing an update takes a turn between a thread's read and its write, and
   main's join one round later: three rounds. */
#include <pthread.h>
#include <assert.h>
int x = 0;
void *t(void *a)
{
  x = x + 1;
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  return 0;
}
