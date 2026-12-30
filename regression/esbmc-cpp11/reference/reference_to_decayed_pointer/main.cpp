#include <cassert>

int seven()
{
  return 7;
}

int call(int (*const &f)())
{
  return f();
}

template <class T>
struct box
{
  T value;
  box(const T &v) : value(v)
  {
  }
};

int main()
{
  assert(call(seven) == 7);
  assert(box<int (*)()>(seven).value() == 7);

  int (*&&moved)() = seven;
  assert(moved() == 7);

  const char *const &text = "ab";
  assert(text[1] == 'b');
  assert(box<const char *>("cd").value[0] == 'c');
}
