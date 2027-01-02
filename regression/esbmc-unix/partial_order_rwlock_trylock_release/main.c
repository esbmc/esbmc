/* #10990: both readers release the rwlock before the joins, so main's write
   trylock takes it. */
#include <pthread.h>
#include <assert.h>
pthread_rwlock_t rw = PTHREAD_RWLOCK_INITIALIZER;
int flag, seen;
void *holder(void *a)
{
  pthread_rwlock_rdlock(&rw);
  flag = 1;
  pthread_rwlock_unlock(&rw);
  return 0;
}
void *other(void *a)
{
  if (flag)
  {
    pthread_rwlock_rdlock(&rw);
    pthread_rwlock_unlock(&rw);
    seen = 1;
  }
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_create(&a, 0, holder, 0);
  pthread_create(&b, 0, other, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  int r = pthread_rwlock_trywrlock(&rw);
  assert(!seen || r == 0);
  return 0;
}
