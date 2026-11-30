#include <pthread.h>
pthread_spinlock_t s;
void *t(void *a)
{
  pthread_spin_lock(&s);
  pthread_spin_unlock(&s);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_spin_init(&s, PTHREAD_PROCESS_PRIVATE);
  pthread_create(&id, 0, t, 0);
  if (pthread_spin_trylock(&s) == 0)
    pthread_spin_unlock(&s);
  return 0;
}
