#include <cassert>
#include <string>

int main()
{
  std::wstring x(L"xyz");

  std::wstring a(L"abc");
  a.replace(1, 1, x);
  assert(a.length() == 5);

  std::wstring b(L"abc");
  b.replace(1, 1, x, 1, 2);
  assert(b.length() == 4);
}
