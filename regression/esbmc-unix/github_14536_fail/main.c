#include <assert.h>
#include <pthread.h>

unsigned flag, x;

void *producer(void *arg)
{
  __atomic_store_n(&flag, 1, __ATOMIC_SEQ_CST);
  x = 1;
  return 0;
}

unsigned load(const unsigned *a)
{
  unsigned v = __atomic_load_n(a, __ATOMIC_SEQ_CST);
  return v;
}

unsigned await(const unsigned *a)
{
  unsigned v = 0;
  do
    v = load(a);
  while (v == 0);
  return v;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, producer, 0);
  while (__atomic_load_n(&flag, __ATOMIC_SEQ_CST) == 0)
    ;
  while (load(&flag) == 0)
    ;
  assert(await(&flag) == 1);
  assert(x == 1);
  pthread_join(t, 0);
  return 0;
}
