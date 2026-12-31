#include <cassert>
#include <string>

int main()
{
  std::string a("abcd");
  char b[4] = {'1', '2', '3', '4'};
  a.copy(b, 2, 1);
  assert(b[2] == 'd');
}
