#include <cassert>
#include <iostream>

int main()
{
  int next = std::cin.peek();
  assert(next == EOF || (next >= 0 && next <= 255));

  int c = std::cin.get();
  if (c == EOF)
    assert(std::cin.eof() && std::cin.fail() && std::cin.gcount() == 0);
  else
    assert(std::cin.good() && std::cin.gcount() == 1);

  std::cin.clear(std::ios::failbit);
  assert(std::cin.peek() == EOF && !std::cin.eof());
}
