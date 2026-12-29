#include <cassert>
#include <iostream>
#include <string>

int main()
{
  std::string word;
  if (std::cin >> word)
    assert(!word.empty() && word[0] != ' ');
}
