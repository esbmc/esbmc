#include <cassert>
#include <iostream>
#include <string>

int main()
{
  std::string line = "ab";
  std::getline(std::cin, line);
  assert(line == "ab");
}
