/* The thread shares no object with main, so only the join needs main to
   run again after the thread's turn. */
#include <pthread.h>
#include <assert.h>
void *t(void *a)
{
  __ESBMC_atomic_begin();
  __ESBMC_atomic_end();
  return 0;
}
int main()
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  pthread_join(a, 0);
  assert(1);
  return 0;
}
