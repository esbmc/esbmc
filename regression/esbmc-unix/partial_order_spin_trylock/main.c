/* #10990: a spin trylock that returns 0 holds the lock, so no update is
   lost. */
#include <pthread.h>
#include <errno.h>
#include <assert.h>
pthread_spinlock_t s;
int x, done1, done2;
void *t(void *a)
{
  int r = pthread_spin_trylock(&s);
  assert(r == 0 || r == EBUSY);
  if (r == 0)
  {
    int tmp = x;
    x = tmp + 1;
    done1 = 1;
    pthread_spin_unlock(&s);
  }
  return 0;
}
void *u(void *a)
{
  pthread_spin_lock(&s);
  int tmp = x;
  x = tmp + 1;
  done2 = 1;
  pthread_spin_unlock(&s);
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_spin_init(&s, PTHREAD_PROCESS_PRIVATE);
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, u, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == done1 + done2);
  return 0;
}
