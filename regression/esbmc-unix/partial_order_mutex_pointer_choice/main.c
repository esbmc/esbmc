#include <assert.h>
#include <pthread.h>
int nondet_int(void);
struct account
{
  pthread_mutex_t m;
  int balance;
};
struct account a1 = {PTHREAD_MUTEX_INITIALIZER, 0};
struct account a2 = {PTHREAD_MUTEX_INITIALIZER, 0};
void *t(void *arg)
{
  struct account *a = nondet_int() ? &a1 : &a2;
  pthread_mutex_lock(&a->m);
  int v = a->balance;
  a->balance = v + 1;
  pthread_mutex_unlock(&a->m);
  return 0;
}
int main()
{
  pthread_t x, y;
  pthread_create(&x, 0, t, 0);
  pthread_create(&y, 0, t, 0);
  pthread_join(x, 0);
  pthread_join(y, 0);
  assert(a1.balance + a2.balance == 2);
  return 0;
}
