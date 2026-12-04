/* #10990: only main accesses p and a, so each read takes main's latest
   write that happened. */
#include <pthread.h>
#include <assert.h>
int x, p, a[2];
void *t(void *arg)
{
  x = 1;
  return 0;
}
int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  int r = x;
  if (r)
    p = 2;
  else
    p = 1;
  a[r] = p;
  pthread_join(id, 0);
  assert(p == (r ? 2 : 1));
  assert(a[r] == p && a[1 - r] == 0);
  return 0;
}
