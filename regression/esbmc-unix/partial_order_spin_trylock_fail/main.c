/* #10990: a spin trylock that finds the lock held may still return while
   the holder is between its read and its write. */
#include <pthread.h>
#include <errno.h>
#include <assert.h>
pthread_spinlock_t s;
int x;
void *t(void *a)
{
  if (pthread_spin_trylock(&s) == 0)
    pthread_spin_unlock(&s);
  x = x + 1;
  return 0;
}
void *u(void *a)
{
  pthread_spin_lock(&s);
  int tmp = x;
  x = tmp + 1;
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
  assert(x == 2);
  return 0;
}
