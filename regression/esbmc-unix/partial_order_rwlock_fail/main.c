/* #10990: reading x under a read lock and writing it back under a separate
   write lock lets the other thread's increment fall between them. */
#include <pthread.h>
#include <assert.h>
int x = 0;
pthread_rwlock_t rw = PTHREAD_RWLOCK_INITIALIZER;
void *t(void *a)
{
  pthread_rwlock_rdlock(&rw);
  int tmp = x;
  pthread_rwlock_unlock(&rw);
  pthread_rwlock_wrlock(&rw);
  x = tmp + 1;
  pthread_rwlock_unlock(&rw);
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  return 0;
}
