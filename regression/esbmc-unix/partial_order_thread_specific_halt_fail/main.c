/* #10990: a thread keeps its key value when main halts at its loop bound. */
#include <assert.h>
#include <pthread.h>

pthread_key_t key;

void *worker(void *arg)
{
  pthread_setspecific(key, arg);
  assert(pthread_getspecific(key) != arg);
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_key_create(&key, 0);
  pthread_create(&t, 0, worker, (void *)1);
  while (1)
    ;
  return 0;
}
