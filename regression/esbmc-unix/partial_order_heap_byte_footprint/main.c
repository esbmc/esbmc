/* The footprint of a write through a pointer names the pointer's offset,
   which the slicer must keep for the memory model. */
#include <pthread.h>
#include <stdlib.h>
#include <assert.h>
char *buf;
void *t1(void *a)
{
  buf[0] = 4;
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
