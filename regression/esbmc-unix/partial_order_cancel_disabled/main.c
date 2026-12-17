#include <assert.h>
#include <pthread.h>

int done;

void *t(void *arg)
{
  pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, 0);
  pthread_testcancel();
  done = 1;
  return 0;
}

int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_cancel(id);
  pthread_join(id, 0);
  assert(done == 1);
  return 0;
}
