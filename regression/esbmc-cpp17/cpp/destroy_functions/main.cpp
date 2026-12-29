#include <cassert>
#include <memory>

int alive = 0;

struct Item
{
  int value = 3;
  Item()
  {
    alive++;
  }
  ~Item()
  {
    alive--;
  }
};

int main()
{
  alignas(Item) unsigned char storage[3 * sizeof(Item)];
  Item *p = reinterpret_cast<Item *>(storage);
  std::uninitialized_default_construct_n(p, 3);
  assert(alive == 3 && p[2].value == 3);
  assert(std::destroy_n(p, 1) == p + 1);
  assert(alive == 2);
  std::destroy(p + 1, p + 3);
  assert(alive == 0);

  int n[2] = {1, 2};
  std::uninitialized_value_construct(n, n + 2);
  assert(n[0] == 0 && n[1] == 0);
}
