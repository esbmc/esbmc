#include <cassert>
#include <string>
#include <type_traits>

int main()
{
  // Even an explicit string(int) would enable overloads that use
  // is_constructible to accept string-like arguments.
  assert((!std::is_constructible<std::string, int>::value));

  std::string S = std::string();
  std::string T = std::string();
  assert(T == S);
}
