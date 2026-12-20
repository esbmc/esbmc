#include <cassert>
#include <pthread.h>

struct S
{
  int x, y;
} s1, s2;

int one()
{
  return 1;
}

void *t(void *)
{
  (nondet_int() ? s1 : s2).y = one();
  return 0;
}

int main()
{
  pthread_t id;
  pthread_create(&id, 0, t, 0);
  pthread_join(id, 0);
  assert(s1.y + s2.y == 1);
  return 0;
}
