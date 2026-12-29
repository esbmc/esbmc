#include <cassert>
#include <stdexcept>
#include <string>

int main()
{
  std::string t("abc");
  try
  {
    t.replace(4, 0, "xy");
  }
  catch (std::out_of_range &)
  {
    assert(t.length() == 5);
  }
}
