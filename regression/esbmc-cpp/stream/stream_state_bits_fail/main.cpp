#include <cassert>
#include <iostream>

int main()
{
  std::cin.setstate(std::ios::failbit);
  assert(std::cin.eof());
}
