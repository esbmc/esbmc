/* #10990: two elements read in one atomic statement may see the thread's
   writes. */
#include <pthread.h>
#include <assert.h>
int a[2];
void *t(void *arg)
{
  __ESBMC_atomic_begin();
  a[0] = 1;
  a[1] = 1;
  __ESBMC_atomic_end();
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  __ESBMC_atomic_begin();
  int s = a[0] + a[1];
  __ESBMC_atomic_end();
  assert(s != 2);
  pthread_join(id, 0);
  return 0;
}
