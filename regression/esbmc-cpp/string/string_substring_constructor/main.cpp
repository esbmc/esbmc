#include <cassert>
#include <stdexcept>
#include <string>

int main()
{
  const std::string s = "abcd";
  std::string a(s, 1);
  assert(a == "bcd");
  std::string b(s, 1, 2);
  assert(b == "bc");

  // The count may be too large, and the position may be the end.
  std::string c(s, 2, 9);
  assert(c == "cd");
  std::string d(s, 4);
  assert(d.empty());

  bool caught = false;
  try
  {
    std::string e(s, 5);
  }
  catch (const std::out_of_range &)
  {
    caught = true;
  }
  assert(caught);
}
