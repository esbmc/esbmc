/* #10990: a detached thread still runs alongside main. */
#include <pthread.h>
#include <assert.h>
int x;
void *t(void *arg)
{
  assert(x != 2);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_detach(id);
  x = 1;
  return 0;
}
