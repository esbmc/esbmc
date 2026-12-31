#include <assert.h>
int nondet_int(void);
int x, y, z;
struct inner
{
  int *p;
  int *pq;
};
struct outer
{
  int n;
  struct inner in;
};
struct outer ga[2];
int main(void)
{
  ga[0].in.p = &x;
  ga[0].in.pq = &z;
  ga[1].in.p = &y;
  ga[1].in.pq = &z;
  int *p = ga[nondet_int() & 1].in.p;
  *p = 1;
  assert(x + y == 1 && z == 0);
}
