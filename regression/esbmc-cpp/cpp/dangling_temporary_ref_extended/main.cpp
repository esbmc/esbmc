// #8090: a reference bound to a call's prvalue result, or to a temporary
// constructed from an argument temporary, extends that result's lifetime
// ([class.temporary]/6); only the argument temporaries die at the ';', so
// these reads are valid. Twin of dangling_temporary_ref.
#include <cassert>

static int add(const int &a, const int &b)
{
  return a + b;
}

struct S
{
  int v;
  S(const int &x) : v(x)
  {
  }
  ~S()
  {
  }
};

int main()
{
  const int &r = add(4, 2);
  const S &s = S(7);
  assert(r == 6);
  assert(s.v == 7);
  return 0;
}
