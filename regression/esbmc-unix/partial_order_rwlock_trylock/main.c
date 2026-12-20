/* #10990: a write trylock that succeeds excludes the other writer, so no
   update is lost. */
#include <pthread.h>
#include <assert.h>
pthread_rwlock_t rw = PTHREAD_RWLOCK_INITIALIZER;
int x, done1, done2;
void *t(void *a)
{
  if (pthread_rwlock_trywrlock(&rw) == 0)
  {
    int tmp = x;
    x = tmp + 1;
    done1 = 1;
    pthread_rwlock_unlock(&rw);
  }
  return 0;
}
void *u(void *a)
{
  if (pthread_rwlock_trywrlock(&rw) == 0)
  {
    int tmp = x;
    x = tmp + 1;
    done2 = 1;
    pthread_rwlock_unlock(&rw);
  }
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, u, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == done1 + done2);
  return 0;
}
