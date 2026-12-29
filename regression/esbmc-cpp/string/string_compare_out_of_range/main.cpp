#include <cassert>
#include <stdexcept>
#include <string>

int main()
{
  std::string s("abc"), t("x");
  int caught = 0;
  try
  {
    s.compare(4, 0, "x");
  }
  catch (std::out_of_range &)
  {
    caught++;
  }
  try
  {
    s.compare(4, 0, "x", 1);
  }
  catch (std::out_of_range &)
  {
    caught++;
  }
  try
  {
    s.compare(4, 0, t);
  }
  catch (std::out_of_range &)
  {
    caught++;
  }
  try
  {
    s.compare(4, 0, t, 0, 1);
  }
  catch (std::out_of_range &)
  {
    caught++;
  }
  try
  {
    s.compare(0, 1, t, 2, 0);
  }
  catch (std::out_of_range &)
  {
    caught++;
  }
  assert(caught == 5);
}
