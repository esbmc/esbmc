/* #10990: without the mutex, the thread may read main's intermediate write. */
#include <pthread.h>
#include <assert.h>
void *t(void *arg)
{
  int x = *(int *)arg;
  assert(x == 0 || x == 2);
  return 0;
}
int main()
{
  int v = 0;
  pthread_t id;
  pthread_create(&id, 0, t, &v);
  v = 1;
  v = 2;
  pthread_join(id, 0);
  return 0;
}
