// A label in a GNU statement expression is lowered by convert_label.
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

bool nondet_bool();

int main()
{
  bool skip = nondet_bool();
  int r = ({
    int t = 0;
    if (skip)
      goto end;
  first:
    t = S(5).v;
  end:;
    t;
  });
  assert(destroyed == (skip ? 0 : 1));
  assert(r == (skip ? 0 : 5));
}
