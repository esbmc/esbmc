#include <cassert>
#include <cstddef>
#include <iterator>
#include <vector>

// Copies share the counter, so a second pass over the range does not see 1.
struct reader
{
  typedef std::input_iterator_tag iterator_category;
  typedef int value_type;
  typedef std::ptrdiff_t difference_type;
  typedef const int *pointer;
  typedef const int &reference;

  int *next;
  int value;

  const int &operator*() const
  {
    return value;
  }
  reader &operator++()
  {
    value = ++*next;
    return *this;
  }
  reader operator++(int)
  {
    reader old = *this;
    ++*this;
    return old;
  }
  bool operator==(const reader &other) const
  {
    return value == other.value;
  }
  bool operator!=(const reader &other) const
  {
    return value != other.value;
  }
};

int main()
{
  int next = 1;
  reader first = {&next, 1}, last = {&next, 4};
  std::vector<int> v(1, 9);
  v.insert(v.begin(), first, last);
  assert(v.size() == 4);
  assert(v[0] == 1 && v[1] == 2 && v[2] == 3 && v[3] == 9);
}
