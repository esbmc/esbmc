/* #10990: another reader's unlock does not release r's read lock, so the
   writer never runs while r is inside. */
#include <pthread.h>
#include <assert.h>
int inside = 0;
pthread_rwlock_t rw = PTHREAD_RWLOCK_INITIALIZER;
void *r(void *a)
{
  pthread_rwlock_rdlock(&rw);
  inside = 1;
  inside = 0;
  pthread_rwlock_unlock(&rw);
  return 0;
}
void *other(void *a)
{
  pthread_rwlock_rdlock(&rw);
  pthread_rwlock_unlock(&rw);
  return 0;
}
void *w(void *a)
{
  pthread_rwlock_wrlock(&rw);
  assert(!inside);
  pthread_rwlock_unlock(&rw);
  return 0;
}
int main()
{
  pthread_t a, b, c;
  pthread_create(&a, 0, r, 0);
  pthread_create(&b, 0, other, 0);
  pthread_create(&c, 0, w, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  pthread_join(c, 0);
  return 0;
}
