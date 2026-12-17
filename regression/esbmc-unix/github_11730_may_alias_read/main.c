#include <pthread.h>
int a, b;
int *g;
void *t(void *x)
{
  int v = *g;
  return 0;
}
int main()
{
  pthread_t id;
  g = &a;
  pthread_create(&id, 0, t, 0);
  b = 2;
  pthread_join(id, 0);
  g = &b;
  return 0;
}
