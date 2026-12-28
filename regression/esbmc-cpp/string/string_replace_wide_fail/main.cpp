#include <cassert>
#include <string>

int main()
{
  std::wstring a(L"abc");
  std::wstring x(L"xyz");
  a.replace(1, 1, x);
  assert(a.length() == 3);
}
