/* #10990: a race through a pointer held in a variable-length array element. */
#include <pthread.h>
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
  int seen = g;
  pthread_join(t, 0);
  return seen;
}
