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
  std::uninitialized_value_construct_n(p, 3);
  std::destroy_at(p);
  assert(alive == 0);
}
