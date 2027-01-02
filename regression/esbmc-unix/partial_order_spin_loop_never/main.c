/* No thread sets the flag, so main waits forever and never reaches the
 * assertion after its loop. */
#include <pthread.h>
#include <assert.h>
int ready, x;
void *t(void *a)
{
  x = 1;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  int seen = 0;
  while (ready == 0)
    seen = ready;
  assert(0);
  return 0;
}
