#include <cassert>
#include <iostream>
#include <string>

int main()
{
  std::string word;
  if (std::cin >> word)
    assert(!word.empty() && word[0] != ' ');

  // A stream that has failed reads nothing.
  std::string kept = "a";
  std::cin.clear(std::ios::failbit);
  std::cin >> kept;
  std::getline(std::cin, kept);
  assert(kept.size() == 1 && kept[0] == 'a' && !std::cin.eof());
}
