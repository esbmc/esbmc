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

template <class T>
T twice(T x)
{
  union
  {
    char first;
    T copy;
  };
  copy = x;
  return copy + copy;
}

int main()
{
  slot<char> small;
  slot<long long> large;
  small.value = 'a';
  large.value = 1LL << 40;
  large.range.high = 1LL << 41;
  assert(small.value == 'a' && large.value == 1LL << 40);
  assert(large.range.high == 1LL << 41);
  assert(sizeof(small.range) == 2 && sizeof(large.range) == 16);

  assert(twice('!') == 'B' && twice(1LL << 40) == 1LL << 41);
}
