/* #10990: a lock of one element of a struct's mutex array does not exclude a
   lock of another element. */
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
void *deposit_lock1(void *a)
{
  pthread_mutex_lock(&b.locks[1]);
  int v = b.balance;
  b.balance = v + 1;
  pthread_mutex_unlock(&b.locks[1]);
  return 0;
}
int main()
{
  pthread_t x, y;
  k = nondet_int();
  __ESBMC_assume(k >= 0 && k < 2);
  pthread_create(&x, 0, deposit, 0);
  pthread_create(&y, 0, deposit_lock1, 0);
  pthread_join(x, 0);
  pthread_join(y, 0);
  assert(b.balance == 2);
  return 0;
}
