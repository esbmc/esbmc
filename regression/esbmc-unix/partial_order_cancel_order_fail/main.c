#include <assert.h>
#include <pthread.h>

int x;

void *t(void *arg)
{
  x = 1;
  pthread_testcancel();
  x = 2;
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
  assert(x == 2);
  return 0;
}
