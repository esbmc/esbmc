/* #10990: each thread reads the value it bound to a key. */
#include <assert.h>
#include <pthread.h>
#include <stdint.h>

pthread_key_t key;
int x;

void *worker(void *arg)
{
  pthread_setspecific(key, arg);
  x = (int)(intptr_t)pthread_getspecific(key);
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_key_create(&key, 0);
  pthread_setspecific(key, (void *)1);
  pthread_create(&t, 0, worker, (void *)2);
  assert(pthread_getspecific(key) == (void *)1);
  pthread_join(t, 0);
  assert(x == 2);
  return 0;
}
