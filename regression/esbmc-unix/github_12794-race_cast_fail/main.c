#include <assert.h>
#include <pthread.h>

int x = 1, y = 2;
int *p = &x;
int *seen;

void *redirect(void *arg)
{
  *(int **)&p = &y;
  return 0;
}

int main()
{
  pthread_t t;
  pthread_create(&t, 0, redirect, 0);
  seen = p;
  pthread_join(t, 0);
  assert(seen == &x);
}
