// The temporary of a statement directly after a case label is destroyed at the
// end of that statement ([class.temporary]/4), so not when the case is skipped.
#include <cassert>

int created, destroyed;

struct S
{
  int v;
  S(int x) : v(x)
  {
    created++;
  }
  ~S()
  {
    destroyed++;
  }
};

int select(int k)
{
  int r = 0;
  switch (k)
  {
  case 1:
  case 2:
    r = S(5).v;
    assert(destroyed == 1);
  case 3:
    r++;
    break;
  default:
    r = S(7).v;
  }
  return r;
}

int nondet_int();

int main()
{
  int k = nondet_int();
  int r = select(k);
  assert(created == destroyed);
  assert(destroyed == (k == 3 ? 0 : 1));
  assert(r == (k == 3 ? 1 : k == 1 || k == 2 ? 6 : 7));
}
