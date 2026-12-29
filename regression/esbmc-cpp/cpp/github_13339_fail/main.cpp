// No temporary exists when its case does not run.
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

int main()
{
  int k = 2, r = 0;
  switch (k)
  {
  case 1:
    r = S(5).v;
    break;
  case 2:
    break;
  }
  assert(destroyed == 1);
}
