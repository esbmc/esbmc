/* #10990: a global pointer to an element of a variable-length array local;
 * its element size is not constant, so the access touches the whole array. */
#include <pthread.h>
#include <assert.h>

int nondet_int();
int g;
int **pp;
void *writer(void *arg)
{
  **pp = 1;
  return 0;
}
int main(void)
{
  int n = nondet_int();
  __ESBMC_assume(n >= 1 && n <= 2);
  int *arr[2][n];
  arr[0][0] = &g;
  pp = &arr[0][0];
  pthread_t t;
  pthread_create(&t, 0, writer, 0);
  assert(g == 1);
  pthread_join(t, 0);
  return 0;
}
