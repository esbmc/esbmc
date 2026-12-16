#include <assert.h>
#include <pthread.h>

void *t(void *arg)
{
  pthread_testcancel();
  return 0;
}

int main()
{
  pthread_t id;
  void *result;
  pthread_create(&id, 0, t, 0);
  pthread_cancel(id);
  pthread_join(id, &result);
  assert(result == 0 || result == PTHREAD_CANCELED);
  return 0;
}
