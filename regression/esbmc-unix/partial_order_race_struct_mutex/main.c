/* #10990: accesses to a struct's field under the mutex that is another of
   its fields do not race. */
#include <pthread.h>
struct counter
{
  pthread_mutex_t m;
  int n;
} c;
void *t(void *a)
{
  pthread_mutex_lock(&c.m);
  c.n = c.n + 1;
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
  return 0;
}
