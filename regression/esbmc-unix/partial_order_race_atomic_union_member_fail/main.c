/* #10990: an _Atomic union member races with a plain member it overlaps. */
#include <pthread.h>
union U
{
  _Atomic int f;
  long g;
} u;
void *thr(void *arg)
{
  u.f = 1;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, thr, 0);
  long r = u.g;
  pthread_join(id, 0);
  return 0;
}
