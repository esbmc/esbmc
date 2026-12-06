/* #10990: pthread_detach's result depends on whether its thread has ended. */
#include <pthread.h>
#include <assert.h>
void *t(void *arg)
{
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  int r = pthread_detach(id);
  assert(r == 0);
  return 0;
}
