#include <cassert>
#include <climits>
#include <iostream>

int main()
{
  int value, count = 0;
  while (count < 3 && std::cin >> value)
    ++count;
  assert(count == 3 || std::cin.fail());

  std::cin.clear();
  value = 5;
  std::cin >> value;
  if (std::cin.fail())
    assert(value == 5 || value == 0 || value == INT_MIN || value == INT_MAX);

  // A stream that has failed reads nothing.
  char c = 'c';
  value = 5;
  std::cin.clear(std::ios::failbit);
  std::cin >> value >> c;
  assert(value == 5 && c == 'c' && !std::cin.eof());
}
