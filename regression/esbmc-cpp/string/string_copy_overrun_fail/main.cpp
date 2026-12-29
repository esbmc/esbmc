#include <cassert>
#include <string>

int main()
{
  std::string a("abcd");
  char b[2];
  a.copy(b, 3, 1);
}
