/* #10990: t may hold the write lock at main's read trylock. */
#include <pthread.h>
#include <assert.h>
pthread_rwlock_t rw = PTHREAD_RWLOCK_INITIALIZER;
int x;
void *t(void *a)
{
  pthread_rwlock_wrlock(&rw);
  x = 1;
  pthread_rwlock_unlock(&rw);
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  int r = pthread_rwlock_tryrdlock(&rw);
  assert(r == 0);
  return 0;
}
