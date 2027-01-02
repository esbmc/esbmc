/* Each call leaves a trace: a shared count, a static count or a local written
 * through a pointer, and the last loop can be left inside an atomic section. So
 * no iteration is dropped, and main can see the count the second one leaves. */
#include <assert.h>
#include <pthread.h>

int ready, count;

int counted(void)
{
  count = count + 1;
  return ready;
}

int third(void)
{
  static int calls;
  return ++calls == 3;
}

int stepped(int *i)
{
  *i = *i + 1;
  return *i == 2;
}

void *worker(void *arg)
{
  int i = 0;
  while (counted() == 0)
    ;
  while (third() == 0)
    ;
  while (stepped(&i) == 0)
    ;
  while (1)
  {
    __ESBMC_atomic_begin();
    if (ready)
      break;
    __ESBMC_atomic_end();
  }
  __ESBMC_atomic_end();
  return 0;
}

int main(void)
{
  pthread_t t;
  pthread_create(&t, 0, worker, 0);
  assert(count < 2);
  return 0;
}
