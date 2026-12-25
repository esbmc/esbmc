// A switch in a GNU statement expression is lowered by convert_switch_case.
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

int nondet_int();

int main()
{
  int k = nondet_int();
  int r = ({
    int t = 0;
    switch (k)
    {
    case 1:
      t = S(5).v;
      break;
    case 2:
      break;
    }
    t;
  });
  assert(destroyed == (k == 1 ? 1 : 0));
  assert(r == (k == 1 ? 5 : 0));
}
