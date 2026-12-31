#include <cassert>

struct Item
{
  int x = 3;
  int y = x + 1;
};

int main()
{
  Item a{5};
  assert(a.y == 4);
}
