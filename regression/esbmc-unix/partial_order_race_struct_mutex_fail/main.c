/* #10990: a thread that writes a struct's field without the struct's mutex
   races with one that holds it. */
#include <pthread.h>
struct counter
{
  pthread_mutex_t m;
  int n;
} c;
void *t1(void *a)
{
  pthread_mutex_lock(&c.m);
  c.n = c.n + 1;
  pthread_mutex_unlock(&c.m);
  return 0;
}
void *t2(void *a)
{
  c.n = 5;
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_mutex_init(&c.m, 0);
  pthread_create(&a, 0, t1, 0);
  pthread_create(&b, 0, t2, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  return 0;
}
