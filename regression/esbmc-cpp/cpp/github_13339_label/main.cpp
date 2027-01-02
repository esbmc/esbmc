// A goto past a labelled statement does not destroy that statement's temporary.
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
  assert(destroyed == (skip ? 0 : 1));
  assert(r == (skip ? 0 : 5));
}
