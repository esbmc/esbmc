#include <cassert>
#include <iostream>

int main()
{
  int value, count = 0;
  while (count < 3 && std::cin >> value)
    ++count;
  assert(count == 3 || std::cin.fail());
}
