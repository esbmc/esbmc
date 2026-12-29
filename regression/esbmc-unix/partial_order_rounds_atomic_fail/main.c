/* A thread may see the other's increment or not, in either order. */
#include <pthread.h>
#include <assert.h>
int x = 0;
void *t(void *a)
{
  __ESBMC_atomic_begin();
  int seen = x;
  x = x + 1;
  __ESBMC_atomic_end();
  assert(seen == 0);
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  return 0;
}
