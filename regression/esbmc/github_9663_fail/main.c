#include <pthread.h>
#include <assert.h>

/* The second thread does not take the lock, so an increment can be lost: the
 * cut iterations must not hide that (#9663). */
unsigned lock, x;

void *locked(void *arg)
{
  while (__atomic_exchange_n(&lock, 1, __ATOMIC_SEQ_CST))
    ;
  x++;
  __atomic_store_n(&lock, 0, __ATOMIC_SEQ_CST);
  return 0;
}

void *unlocked(void *arg)
{
  unsigned t = x;
  x = t + 1;
  return 0;
}

int main(void)
{
  pthread_t t1, t2;
  pthread_create(&t1, 0, locked, 0);
  pthread_create(&t2, 0, unlocked, 0);
  pthread_join(t1, 0);
  pthread_join(t2, 0);
  assert(x == 2);
  return 0;
}
