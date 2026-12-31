/* #10990: the mutex fields of two elements of a global array of structs are
   two locks. */
#include <pthread.h>
#include <assert.h>
struct counter
{
  int n;
  pthread_mutex_t m;
} c[2];
int x;
void *t(void *a)
{
  int i = (int)(long)a;
  pthread_mutex_lock(&c[i].m);
  int v = x;
  x = v + 1;
  pthread_mutex_unlock(&c[i].m);
  return 0;
}
int main()
{
  pthread_t a, b;
  pthread_mutex_init(&c[0].m, 0);
  pthread_mutex_init(&c[1].m, 0);
  pthread_create(&a, 0, t, (void *)0);
  pthread_create(&b, 0, t, (void *)1);
  pthread_join(a, 0);
  pthread_join(b, 0);
  assert(x == 2);
  return 0;
}
