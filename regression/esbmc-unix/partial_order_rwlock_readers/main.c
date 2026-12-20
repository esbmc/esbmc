/* #10990: a write lock excludes the read lock, so neither thread sees the
   other inside. */
#include <pthread.h>
#include <assert.h>
int inside1 = 0, inside2 = 0, seen = 0;
pthread_rwlock_t rw;
void *r1(void *a)
{
  pthread_rwlock_rdlock(&rw);
  inside1 = 1;
  if (inside2)
    seen = 1;
  inside1 = 0;
  pthread_rwlock_unlock(&rw);
  return 0;
}
void *r2(void *a)
{
  pthread_rwlock_wrlock(&rw);
  inside2 = 1;
  if (inside1)
    seen = 1;
  inside2 = 0;
  pthread_rwlock_unlock(&rw);
  return 0;
}
int main()
{
  pthread_rwlock_init(&rw, 0);
  pthread_t a, b;
  pthread_create(&a, 0, r1, 0);
  pthread_create(&b, 0, r2, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(!seen);
  pthread_rwlock_destroy(&rw);
  return 0;
}
