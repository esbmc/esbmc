#include <string>

int nondet_int();

int main()
{
  std::string s("a");
  if (nondet_int())
    s.pop_back();
  s.pop_back();
  return 0;
}
