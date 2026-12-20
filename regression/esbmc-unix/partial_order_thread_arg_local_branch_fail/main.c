/* #10990: the thread may write main's local in a branch, so x may be 2. */
#include <assert.h>
#include <pthread.h>
int nondet_int();
void *t(void *arg)
{
  if (nondet_int())
    *(int *)arg = 2;
  return 0;
}
int main(void)
{
  pthread_t id;
  int x = 0;
  pthread_create(&id, 0, t, &x);
  pthread_join(id, 0);
  assert(x == 0);
  return 0;
}
