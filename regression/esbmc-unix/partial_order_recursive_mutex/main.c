/* #10990: a recursive mutex its owner already holds nests, so audit() does
 * not wait for the teller's own lock, and the check keeps the balance. */
#include <pthread.h>
#include <assert.h>
pthread_mutex_t m;
int balance = 100;
int audits;
void audit()
{
  pthread_mutex_lock(&m);
  audits++;
  pthread_mutex_unlock(&m);
}
void *teller(void *arg)
{
  pthread_mutex_lock(&m);
  audit();
  if (balance >= 60)
    balance -= 60;
  assert(balance >= 0);
  pthread_mutex_unlock(&m);
  return 0;
}
int main()
{
  pthread_mutexattr_t attr;
  pthread_mutexattr_init(&attr);
  pthread_mutexattr_settype(&attr, PTHREAD_MUTEX_RECURSIVE);
  pthread_mutex_init(&m, &attr);
  pthread_t a, b;
  pthread_create(&a, 0, teller, 0);
  pthread_create(&b, 0, teller, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(audits == 2);
  return 0;
}
