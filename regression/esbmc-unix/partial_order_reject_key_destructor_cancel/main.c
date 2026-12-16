/* #10990: symex ends a cancelled thread without its destructors. */
#include <assert.h>
#include <pthread.h>

pthread_key_t key;
int freed;

void dtor(void *v) { freed = 1; }

void *worker(void *arg)
{
  pthread_setspecific(key, arg);
  pthread_testcancel();
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_key_create(&key, dtor);
  pthread_create(&t, 0, worker, (void *)1);
  pthread_cancel(t);
  pthread_join(t, 0);
  assert(freed);
  return 0;
}
