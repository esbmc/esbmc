#include <cassert>
#include <iostream>

int main()
{
  std::cin.setstate(std::ios::eofbit);
  assert(std::cin.eof() && !std::cin.fail());
  assert(!std::cin.bad() && !std::cin.good());

  std::cin.clear(std::ios::failbit);
  assert(std::cin.fail() && !std::cin.eof() && !std::cin.bad());

  std::cin.clear(std::ios::badbit);
  assert(std::cin.bad() && std::cin.fail() && !std::cin.eof());
}
