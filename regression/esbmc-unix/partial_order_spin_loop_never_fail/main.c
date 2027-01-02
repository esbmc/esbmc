/* main waits forever, which stops only main: the thread's violation is still
 * reachable. */
#include <pthread.h>
#include <assert.h>
int ready, x;
void *t(void *a)
{
  x = 1;
  assert(x == 0);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  int seen = 0;
  while (ready == 0)
    seen = ready;
  return 0;
}
