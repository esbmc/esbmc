#include <assert.h>
#include <pthread.h>

int done;

void *t(void *arg)
{
  pthread_testcancel();
  if (arg)
    done = 1;
  return 0;
}

int main()
{
  pthread_t a, b;
  pthread_create(&a, 0, t, (void *)1);
  pthread_create(&b, 0, t, 0);
  pthread_cancel(b);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(done == 1);
  return 0;
}
