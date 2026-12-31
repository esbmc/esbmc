#include <cassert>
#include <string>
#include <type_traits>

int main()
{
  assert((!std::is_constructible<std::string, int>::value));

  std::string S = std::string();
  std::string T = std::string();
  assert(T == S);
}
