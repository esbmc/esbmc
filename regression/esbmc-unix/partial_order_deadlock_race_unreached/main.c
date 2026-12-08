/* With --deadlock-check, t2 and main both wait on m, which t1 still holds,
   so neither write to x happens and they do not race. */
#include <pthread.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int x;
void *t2(void *a)
{
  pthread_mutex_lock(&m);
  x = 2;
  return 0;
}
void *t1(void *a)
{
  pthread_mutex_lock(&m);
  return 0;
}
int main(void)
{
  pthread_t a, b;
  pthread_create(&a, 0, t1, 0);
  pthread_join(a, 0);
  pthread_create(&b, 0, t2, 0);
  pthread_mutex_lock(&m);
  x = 1;
  return 0;
}
