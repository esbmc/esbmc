#include <cassert>
#include <functional>
#include <utility>

int nondet_int();

struct Token
{
  int id;
  explicit Token(int i) : id(i)
  {
  }
  Token(Token &&other) : id(other.id)
  {
    other.id = 0;
  }
};

int last(
  int &a,
  int b,
  int c,
  int d,
  int e,
  int f,
  int g,
  int h,
  int i,
  Token t)
{
  a = b;
  return t.id;
}

int kind(int &)
{
  return 1;
}
int kind(const int &)
{
  return 2;
}
int kind(int &&)
{
  return 3;
}

struct Kind
{
  template <class T>
  int operator()(T &&t) const
  {
    return kind(std::forward<T>(t));
  }
};

template <class F, class... Args>
auto accepts(int, F f, Args... args) -> decltype(f(args...), true)
{
  return true;
}
template <class F, class... Args>
bool accepts(long, F, Args...)
{
  return false;
}

int id(int x)
{
  return x;
}

int main()
{
  using namespace std::placeholders;
  int x = nondet_int(), y = nondet_int();

  assert(std::bind(id, _1)(x) == x);

  // Every placeholder, each on its own argument, in reverse.
  int out = 0;
  Token t(x);
  auto all = std::bind(last, _10, _9, _8, _7, _6, _5, _4, _3, _2, _1);
  assert(all(std::move(t), 8, 7, 6, 5, 4, 3, 2, y, out) == x);
  assert(out == y && t.id == 0);

  // The value category of the argument is kept.
  const int c = 0;
  assert(std::bind(Kind(), _3)(c, 1, x) == 1);
  assert(std::bind(Kind(), _3)(x, 1, c) == 2);
  assert(std::bind(Kind(), _3)(x, c, 1) == 3);

  // One argument more than the placeholder needs, and one too few.
  assert(accepts(0, std::bind(id, _3), 1, 2, 3, 4));
  assert(accepts(0, std::bind(id, _3), 1, 2, 3));
  assert(!accepts(0, std::bind(id, _3), 1, 2));
}
