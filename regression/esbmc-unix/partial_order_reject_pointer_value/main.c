#include <pthread.h>
int *p;
void *t(void *arg)
{
  int l;
  int *q = &l;
  p = q;
  return 0;
}
int main()
{
  pthread_t a;
  pthread_create(&a, 0, t, 0);
  pthread_join(a, 0);
  return 0;
}
