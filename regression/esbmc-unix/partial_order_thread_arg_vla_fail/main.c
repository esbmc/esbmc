/* #10990: a thread argument into a variable-length array local; its element
 * size is not constant, so the access touches the whole array. */
#include <pthread.h>
#include <assert.h>

int nondet_int();
void *writer(void *arg)
{
  int *p = arg;
  p[1] = 7;
  return 0;
}
int main(void)
{
  int n = nondet_int();
  __ESBMC_assume(n >= 2 && n <= 3);
  int a[2][n];
  a[0][1] = 0;
  pthread_t t;
  pthread_create(&t, 0, writer, &a[0][0]);
  assert(a[0][1] == 7);
  pthread_join(t, 0);
  return 0;
}
