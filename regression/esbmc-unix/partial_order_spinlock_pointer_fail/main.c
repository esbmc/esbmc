/* #10990: threads that lock different spinlocks through a pointer can lose
   an update. */
#include <pthread.h>
#include <assert.h>
int x = 0;
pthread_spinlock_t s1, s2;
void increment(pthread_spinlock_t *l)
{
  pthread_spin_lock(l);
  int tmp = x;
  x = tmp + 1;
  pthread_spin_unlock(l);
}
void *t1(void *a)
{
  increment(&s1);
  return 0;
}
void *t2(void *a)
{
  increment(&s2);
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_spin_init(&s1, PTHREAD_PROCESS_PRIVATE);
  pthread_spin_init(&s2, PTHREAD_PROCESS_PRIVATE);
  pthread_create(&a, 0, t1, 0);
  pthread_create(&b, 0, t2, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  return 0;
}
