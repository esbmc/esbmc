#include <cassert>
#include <iostream>

int main()
{
  char c = 'a';
  std::cin.get(c);
  assert(c == 'a');
}
