#include <assert.h>
#include <pthread.h>

struct wrapper
{
  int *a;
};

int x = 1, y = 2;
int *p = &x;

void *redirect(void *arg)
{
  struct wrapper v = {&y};
  *(struct wrapper *)&p = v;
  return 0;
}

int main()
{
  pthread_t t;
  pthread_create(&t, 0, redirect, 0);
  *p = 5;
  pthread_join(t, 0);
  assert(x == 5 || y == 5);
}
