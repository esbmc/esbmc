#include <cassert>
#include <string>

int main()
{
  std::string a("abcd");
  char b[4] = {'1', '2', '3', '4'};
  assert(a.copy(b, 2, 1) == 2);
  assert(b[0] == 'b' && b[1] == 'c' && b[2] == '3');
  assert(a.copy(b, 9, 3) == 1);
  assert(b[0] == 'd' && b[1] == 'c');
  assert(a.copy(b, 1, 4) == 0 && a.copy(b, 0) == 0);
  assert(b[0] == 'd');

  char exact[2];
  a.copy(exact, 2, 2);
  assert(exact[0] == 'c' && exact[1] == 'd');
}
