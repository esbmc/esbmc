#include <cassert>
#include <string>
#include <type_traits>

int main()
{
  // Even an explicit string(int) enables the string overload of to_json
  // for integers in nlohmann/json, making the call ambiguous.
  assert((!std::is_constructible<std::string, int>::value));

  std::string S = std::string();
  std::string T = std::string();
  assert(T == S);
}
