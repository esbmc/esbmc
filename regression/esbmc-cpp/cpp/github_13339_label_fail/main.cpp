// No temporary exists on the path that jumps past the labelled statement.
#include <cassert>

int destroyed;

struct S
{
  int v;
  S(int x) : v(x)
  {
  }
  ~S()
  {
    destroyed++;
  }
};

int read(bool skip)
{
  int r = 0;
  if (skip)
    goto end;
first:
  r = S(5).v;
end:
  return r;
}

bool nondet_bool();

int main()
{
  bool skip = nondet_bool();
  int r = read(skip);
  assert(destroyed == 1);
}
