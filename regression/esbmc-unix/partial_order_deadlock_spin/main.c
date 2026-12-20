/* #10990: both threads take the spinlocks in the same order. */
#include <pthread.h>
pthread_spinlock_t a, b;
void *t(void *arg)
{
  pthread_spin_lock(&a);
  pthread_spin_lock(&b);
  pthread_spin_unlock(&b);
  pthread_spin_unlock(&a);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_spin_init(&a, PTHREAD_PROCESS_PRIVATE);
  pthread_spin_init(&b, PTHREAD_PROCESS_PRIVATE);
  pthread_create(&id, 0, t, 0);
  pthread_spin_lock(&a);
  pthread_spin_lock(&b);
  pthread_spin_unlock(&b);
  pthread_spin_unlock(&a);
  pthread_join(id, 0);
  return 0;
}
