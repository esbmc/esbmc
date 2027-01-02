#include <assert.h>
#include <pthread.h>
#include <stdlib.h>
char *buf;
void *t1(void *a)
{
  ((int *)buf)[0] = 0x01020304;
  return 0;
}
void *t2(void *a)
{
  buf[7] = 1;
  return 0;
}
int main()
{
  pthread_t x, y;
  buf = malloc(8);
  pthread_create(&x, 0, t1, 0);
  pthread_create(&y, 0, t2, 0);
  pthread_join(x, 0);
  pthread_join(y, 0);
  assert(buf[0] == 4);
  return 0;
}
