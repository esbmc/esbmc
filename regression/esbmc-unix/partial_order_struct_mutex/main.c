/* #10990: a mutex that is a field of a global struct orders the accesses to
   the struct's other fields. */
#include <pthread.h>
#include <assert.h>
struct counter
{
  pthread_mutex_t m;
  int n;
} c;
void *t(void *a)
{
  pthread_mutex_lock(&c.m);
  int v = c.n;
  c.n = v + 1;
  pthread_mutex_unlock(&c.m);
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_mutex_init(&c.m, 0);
  pthread_create(&a, 0, t, 0);
  pthread_create(&b, 0, t, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(c.n == 2);
  return 0;
}
