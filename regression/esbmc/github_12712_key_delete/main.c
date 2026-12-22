// https://github.com/esbmc/esbmc/issues/12712
#include <assert.h>
#include <pthread.h>

pthread_key_t key;
int value;
int destructor_ran = 0;

void destructor(void *p)
{
  destructor_ran = 1;
}

void *thread(void *arg)
{
  pthread_setspecific(key, &value);
  pthread_key_delete(key);
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_key_create(&key, destructor);
  pthread_create(&t, 0, thread, 0);
  pthread_join(t, 0);
  assert(!destructor_ran);
}
