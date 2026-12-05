/* #10990: main writes x only before spawning t, the one thread that uses
   it, so t's reads take the latest write program order gives them. */
#include <pthread.h>
#include <assert.h>
int x;
void *t(void *arg)
{
  x = x + 1;
  assert(x == 1);
  return 0;
}
int main()
{
  pthread_t id;
  x = 5;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  return 0;
}
