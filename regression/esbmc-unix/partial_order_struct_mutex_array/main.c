/* #10990: a mutex field of an element of a global array of structs, locked
   at a symbolic index, is the lock of that element. */
#include <pthread.h>
#include <assert.h>
struct counter
{
  int n;
  pthread_mutex_t m;
} c[2];
int i, x;
void *t(void *a)
{
  pthread_mutex_lock(&c[i].m);
  int v = x;
  x = v + 1;
  pthread_mutex_unlock(&c[i].m);
  return 0;
}
int nondet_int();
int main()
{
  pthread_t a, b;
  i = nondet_int();
  __ESBMC_assume(i >= 0 && i < 2);
  pthread_mutex_init(&c[0].m, 0);
  pthread_mutex_init(&c[1].m, 0);
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  return 0;
}
