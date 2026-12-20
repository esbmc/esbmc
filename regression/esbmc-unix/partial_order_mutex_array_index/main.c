/* #10990: a lock of an element at a symbolic index locks the element the
 * index names. */
#include <pthread.h>
#include <assert.h>
int nondet_int(void);
pthread_mutex_t m[3];
int k;
int x;
void *t(void *a)
{
  pthread_mutex_lock(&m[k]);
  int tmp = x;
  x = tmp + 1;
  pthread_mutex_unlock(&m[k]);
  return 0;
}
int main()
{
  pthread_t a, b;
  for (int i = 0; i < 3; i++)
    pthread_mutex_init(&m[i], 0);
  k = nondet_int();
  __ESBMC_assume(k >= 0 && k < 3);
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  return 0;
}
