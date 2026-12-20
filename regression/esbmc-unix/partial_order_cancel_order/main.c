#include <assert.h>
#include <pthread.h>

int x;

void *t(void *arg)
{
  pthread_testcancel();
  x = 1;
  return 0;
}

int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  while (x == 0)
    ;
  pthread_cancel(id);
  pthread_join(id, 0);
  assert(x == 1);
  return 0;
}
