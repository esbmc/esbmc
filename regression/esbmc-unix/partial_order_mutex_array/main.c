/* #10990: each element of a global array of mutexes is a mutex of its own. */
#include <pthread.h>
#include <assert.h>
pthread_mutex_t m[2];
int x, y;
void *t1(void *a)
{
  pthread_mutex_lock(&m[0]);
  int tx = x;
  x = tx + 1;
  pthread_mutex_unlock(&m[0]);
  pthread_mutex_lock(&m[1]);
  int ty = y;
  y = ty + 1;
  pthread_mutex_unlock(&m[1]);
  return 0;
}
void *t2(void *a)
{
  pthread_mutex_lock(&m[1]);
  int ty = y;
  y = ty + 1;
  pthread_mutex_unlock(&m[1]);
  pthread_mutex_lock(&m[0]);
  int tx = x;
  x = tx + 1;
  pthread_mutex_unlock(&m[0]);
  return 0;
}
int main()
{
  pthread_t a, b;
  for (int i = 0; i < 2; i++)
    pthread_mutex_init(&m[i], 0);
  pthread_create(&a, 0, t1, 0);
  pthread_create(&b, 0, t2, 0);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2 && y == 2);
  return 0;
}
