#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
struct s
{
  long a;
  int b;
  int c;
} *p;
void *alloc(size_t n)
{
  return malloc(n);
}
void *t1(void *x)
{
  p->b = 1;
  return 0;
}
void *t2(void *x)
{
  p->c = 2;
  return 0;
}
int main()
{
  pthread_t x, y;
  p = alloc(sizeof(struct s));
  pthread_create(&x, 0, t1, 0);
  pthread_create(&y, 0, t2, 0);
  pthread_join(x, 0);
  pthread_join(y, 0);

  return 0;
}
