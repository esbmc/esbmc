#include <cassert>
#include <stdexcept>
#include <string>

int main()
{
  std::string t("abc");
  std::string x("xy");
  int caught = 0;
  try
  {
    t.replace(4, 0, x);
  }
  catch (std::out_of_range &)
  {
    ++caught;
  }
  try
  {
    t.replace(0, 1, x, 3, 1);
  }
  catch (std::out_of_range &)
  {
    ++caught;
  }
  assert(caught == 2);
  assert(t == "abc");
}
