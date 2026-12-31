/* #10990: a read of one union member may miss a write to another. */
#include <pthread.h>
#include <assert.h>
union U
{
  int i;
  unsigned char c[4];
} u;
struct S
{
  int x;
  union U v;
} s;
void *thr(void *arg)
{
  s.v.i = 0x01020304;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, thr, 0);
  assert(s.v.c[0] == 4);
  pthread_join(id, 0);
  return 0;
}
