#include <cassert>
#include <string>

int main()
{
  using namespace std::string_literals;
  assert("a\0b"s.size() == 1);
}
