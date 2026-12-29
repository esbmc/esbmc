#include <pthread.h>
#include <assert.h>

/* A test-and-set spin lock: an exchange that reads back the 1 it writes
 * changed nothing, so the forward condition holds once those iterations are
 * cut (#9663). */
unsigned lock, x;

void *run(void *arg)
{
  while (__atomic_exchange_n(&lock, 1, __ATOMIC_SEQ_CST))
    ;
  x++;
  __atomic_store_n(&lock, 0, __ATOMIC_SEQ_CST);
  return 0;
}

int main(void)
{
  pthread_t t1, t2;
  pthread_create(&t1, 0, run, 0);
  pthread_create(&t2, 0, run, 0);
  pthread_join(t1, 0);
  pthread_join(t2, 0);
  assert(x == 2);
  return 0;
}
