#include <cassert>
#include <string>

int main()
{
  const std::string a = "hello", b = "l";
  assert(a.rfind(b) == 2);
}
