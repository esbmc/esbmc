/* #10990: main writes x after spawning t, so t may read the initial value
   and x is not private to t. */
#include <pthread.h>
#include <assert.h>
int x;
void *t(void *arg)
{
  assert(x == 5);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  x = 5;
  pthread_join(id, 0);
  return 0;
}
