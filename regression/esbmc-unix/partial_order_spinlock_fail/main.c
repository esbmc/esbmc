/* #10990: the section 2 counter, its spinlock released between its read and
   its write. */
#include <pthread.h>
#include <assert.h>
int x = 0;
pthread_spinlock_t s;
void *t(void *a)
{
  pthread_spin_lock(&s);
  int tmp = x;
  pthread_spin_unlock(&s);
  pthread_spin_lock(&s);
  x = tmp + 1;
  pthread_spin_unlock(&s);
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_spin_init(&s, PTHREAD_PROCESS_PRIVATE);
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  pthread_spin_destroy(&s);
  return 0;
}
