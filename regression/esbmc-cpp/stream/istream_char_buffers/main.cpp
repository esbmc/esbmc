#include <cassert>
#include <cstring>
#include <iomanip>
#include <iostream>

int main()
{
  char word[4], line[4], data[4];
  std::cin >> std::setw(4) >> word;
  assert(std::strlen(word) < 4);

  std::cin.getline(line, 4);
  assert(std::strlen(line) < 4);

  std::cin.read(data, 4);
  assert(std::cin.gcount() == 4 || std::cin.fail());
}
