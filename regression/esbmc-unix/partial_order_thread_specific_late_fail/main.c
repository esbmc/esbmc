/* #10990: a key main creates after the spawn holds the thread's own value. */
#include <assert.h>
#include <pthread.h>

pthread_key_t key;
int ready;

void *worker(void *arg)
{
  if (ready)
  {
    pthread_setspecific(key, arg);
    assert(pthread_getspecific(key) != arg);
  }
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, (void *)1);
  pthread_key_create(&key, 0);
  ready = 1;
  pthread_join(t, 0);
  return 0;
}
