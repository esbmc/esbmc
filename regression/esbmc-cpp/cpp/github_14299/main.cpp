#include <cassert>

// In C++ the result of E1 op= E2 is the lvalue E1 ([expr.ass]/1).
int main()
{
  short s = 0;
  long long wide = (s -= 1u);
  assert(wide == -1);

  short &r = (s += 3u);
  r = 7;
  assert(s == 7);

  (s -= 1u) = 9;
  assert(s == 9);
  return 0;
}
