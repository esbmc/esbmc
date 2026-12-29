/* With --deadlock-check, the deadlock needs t2 to finish a loop past its
   bound, so only the unwinding assertion fails. */
#include <pthread.h>
#include <assert.h>
pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
int x;
void *t1(void *a)
{
  pthread_mutex_lock(&m);
  return 0;
}
void *t2(void *a)
{
  for (int i = 0; i < 5; i++)
    x = x + 1;
  return 0;
}
int main(void)
{
  pthread_t a, b;
  pthread_create(&b, 0, t2, 0);
  pthread_create(&a, 0, t1, 0);
  pthread_join(a, 0);
  pthread_mutex_lock(&m);
  return 0;
}
