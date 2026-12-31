/* #10990: a global struct may hold an array of mutexes next to the data they
   guard; a lock of an element at a symbolic index excludes the same lock. */
#include <pthread.h>
#include <assert.h>
struct bank
{
  int balance;
  pthread_mutex_t locks[2];
} b;
int k;
int nondet_int();
void *deposit(void *a)
{
  pthread_mutex_lock(&b.locks[k]);
  int v = b.balance;
  b.balance = v + 1;
  pthread_mutex_unlock(&b.locks[k]);
  return 0;
}
int main()
{
  pthread_t x, y;
  k = nondet_int();
  __ESBMC_assume(k >= 0 && k < 2);
  pthread_create(&x, 0, deposit, 0);
  pthread_create(&y, 0, deposit, 0);
  pthread_join(x, 0);
  pthread_join(y, 0);
  assert(b.balance == 2);
  return 0;
}
