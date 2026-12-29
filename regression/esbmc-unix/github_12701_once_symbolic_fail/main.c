/* #12701: whether pthread_once runs the routine is symbolic here, which must
 * not keep pthread_exit from unrolling its cleanup handlers exactly. */
#include <assert.h>
#include <pthread.h>

int nondet_int(void);

pthread_once_t once = PTHREAD_ONCE_INIT;
int x;

void init(void)
{
  x++;
}

void *worker(void *arg)
{
  if (nondet_int())
    pthread_once(&once, init);
  pthread_exit(0);
}

int main(void)
{
  pthread_t t;
  if (nondet_int())
    pthread_once(&once, init);
  pthread_create(&t, 0, worker, 0);
  pthread_join(t, 0);
  assert(x == 1);
  return 0;
}
