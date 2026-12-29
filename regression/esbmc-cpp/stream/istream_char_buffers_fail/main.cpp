#include <cassert>
#include <iostream>

int main()
{
  char line[4] = "abc";
  std::cin.getline(line, 4);
  assert(line[0] == 'a');
}
