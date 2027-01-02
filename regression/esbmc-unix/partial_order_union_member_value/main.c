/* #10990: a read of one union member sees writes to the others. */
#include <pthread.h>
#include <assert.h>
union U
{
  int i;
  unsigned char c[4];
  struct
  {
    short lo, hi;
  } h;
} u;
void *thr(void *arg)
{
  u.c[1] = 5;
  u.h.hi = 7;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, thr, 0);
  short hi = u.h.hi;
  unsigned char c1 = u.c[1];
  pthread_join(id, 0);
  assert(u.c[0] == 0);
  assert(u.i == 0x00070500);
  assert(u.h.lo == 0x0500);
  assert(hi != 7 || c1 == 5);
  return 0;
}
