#include <assert.h>
#include <pthread.h>

int g, h;
struct S
{
  int x;
  struct
  {
    int *p;
  } in;
} s = {0, {&g}};

void *t(void *arg)
{
  s.in.p = &h;
  return 0;
}

int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  *s.in.p = 1;
  pthread_join(id, 0);
  assert(g == 1 || h == 1);
  return 0;
}
