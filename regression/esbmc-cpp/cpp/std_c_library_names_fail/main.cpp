#include <cwchar>
#include <cassert>

int main()
{
  assert(std::wcstol(L"42", nullptr, 10) == 24);
}
