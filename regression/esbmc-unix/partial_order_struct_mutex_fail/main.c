/* #10990: two mutex fields of one struct are two locks, so holding one does
   not exclude a thread that holds the other. */
#include <pthread.h>
#include <assert.h>
struct counter
{
  pthread_mutex_t m1;
  pthread_mutex_t m2;
  int n;
} c;
void *t1(void *a)
{
  pthread_mutex_lock(&c.m1);
  int v = c.n;
  c.n = v + 1;
  pthread_mutex_unlock(&c.m1);
  return 0;
}
void *t2(void *a)
{
  pthread_mutex_lock(&c.m2);
  int v = c.n;
  c.n = v + 1;
  pthread_mutex_unlock(&c.m2);
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_mutex_init(&c.m1, 0);
  pthread_mutex_init(&c.m2, 0);
  pthread_create(&a, 0, t1, 0);
  pthread_create(&b, 0, t2, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(c.n == 2);
  return 0;
}
