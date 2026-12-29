#include <pthread.h>
union u
{
  int i;
  char c[4];
} g;
pthread_mutex_t m;
void *t(void *a)
{
  pthread_mutex_lock(&m);
  g.i = 0x01020304;
  pthread_mutex_unlock(&m);
  return 0;
}
int main()
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  pthread_mutex_lock(&m);
  char c = g.c[0];
  pthread_mutex_unlock(&m);
  pthread_join(a, 0);
  __ESBMC_assert(g.c[0] == 4, "the thread's write is seen");
  return c;
}
