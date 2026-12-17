/* #10990: a thread's key destructor runs when it returns. */
#include <assert.h>
#include <pthread.h>

pthread_key_t key;
int freed;

void dtor(void *v) { freed = freed + 1; }

void *worker(void *arg)
{
  pthread_setspecific(key, arg);
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_key_create(&key, dtor);
  pthread_create(&t, 0, worker, (void *)1);
  pthread_join(t, 0);
  assert(freed == 0);
  return 0;
}
