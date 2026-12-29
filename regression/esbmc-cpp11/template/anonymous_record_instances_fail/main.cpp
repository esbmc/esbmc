#include <cassert>

template <class T>
struct slot
{
  union
  {
    char empty;
    T value;
  };
  struct
  {
    T low, high;
  } range;
};

int main()
{
  slot<char> small;
  slot<long long> large;
  small.value = 'a';
  large.value = 1LL << 40;
  assert(large.value == 0);
}
