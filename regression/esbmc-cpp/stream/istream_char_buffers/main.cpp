#include <cassert>
#include <cstring>
#include <iomanip>
#include <iostream>

int main()
{
  char word[4], line[4], data[4];
  if (std::cin >> std::setw(4) >> word)
    assert(std::strlen(word) < 4);

  std::cin.getline(line, 4);
  assert(std::strlen(line) < 4);

  std::cin.read(data, 4);
  assert(std::cin.gcount() == 4 || std::cin.fail());

  // A stream that has failed reads nothing.
  char kept[4] = "abc";
  std::cin.clear(std::ios::failbit);
  std::cin >> kept;
  assert(!std::strcmp(kept, "abc"));
  std::cin.read(kept, 3);
  assert(!std::strcmp(kept, "abc") && std::cin.gcount() == 0);
  assert(std::cin.readsome(kept, 3) == 0 && !std::strcmp(kept, "abc"));
  std::cin.getline(kept, 4);
  assert(std::cin.gcount() == 0 && kept[0] == 0 && !std::cin.eof());
}
