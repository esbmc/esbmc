/* #10990: two accesses to an _Atomic member of a union do not race. */
#include <pthread.h>
union U
{
  _Atomic int f;
  long g;
} u;
struct S
{
  int x;
  union U v;
} s;
void *thr(void *arg)
{
  u.f = 1;
  s.v.f = 1;
  s.x = 1;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, thr, 0);
  u.f = 2;
  int r = s.v.f;
  pthread_join(id, 0);
  return 0;
}
