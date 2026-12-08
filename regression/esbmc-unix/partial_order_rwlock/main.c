/* #10990: write locks exclude each other and every read lock, so no
   increment is lost and the reader sees x before or after each one. */
#include <pthread.h>
#include <assert.h>
int x = 0;
pthread_rwlock_t rw = PTHREAD_RWLOCK_INITIALIZER;
void *writer(void *a)
{
  pthread_rwlock_wrlock(&rw);
  x = x + 1;
  pthread_rwlock_unlock(&rw);
  return 0;
}
void *reader(void *a)
{
  pthread_rwlock_rdlock(&rw);
  int v = x;
  assert(v == x);
  pthread_rwlock_unlock(&rw);
  return 0;
}
int main()
{
  pthread_t a, b, c;
  pthread_create(&a, 0, writer, 0);
  pthread_create(&b, 0, writer, 0);
  pthread_create(&c, 0, reader, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  pthread_join(c, 0);
  assert(x == 2);
  return 0;
}
