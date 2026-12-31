/* #12005: a function with no body may write a static data member, which has
 * external linkage ([class.static.data]), and a member of a global object. */
#include <cassert>

void set();

struct S
{
  static int count;
  int m;
  virtual ~S()
  {
  }
};
int S::count = 1;
S s;

int main()
{
  s.m = 1;
  set();
  assert(S::count == 1);
  assert(s.m == 1);
}
