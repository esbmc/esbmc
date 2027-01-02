/* With --deadlock-check, a loop cut at its bound while t1 holds m leaves t2
   waiting forever. The unwinding assertion is still reached. */
#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
unsigned f(unsigned n)
{
  unsigned r = 0;
  while (n--)
    r++;
  return r;
}
void *t2(void *a)
{
  pthread_mutex_lock(&m);
  pthread_mutex_unlock(&m);
  return 0;
}
void *t1(void *a)
{
  pthread_t b;
  pthread_mutex_lock(&m);
  pthread_create(&b, 0, t2, 0);
  f(5);
  pthread_mutex_unlock(&m);
  return 0;
}
int main(void)
{
  pthread_t a;
  pthread_create(&a, 0, t1, 0);
  return 0;
}
