#include <cassert>

struct Node
{
  int x = 1;
  int *self = &x;
  int all[2] = {x, x + 1};
};

struct Text
{
  int v;
  Text(int x) : v(x)
  {
  }
  Text(const Text &other) : v(other.v)
  {
  }
  ~Text()
  {
    v = 0;
  }
};

struct Pair
{
  int x = 2;
  Text a = x;
  Text b{x + 1};
  int sum = a.v + b.v;
};

int main()
{
  Node *n = new Node{3};
  assert(n->self == &n->x && *n->self == 3 && n->all[1] == 4);
  delete n;
  Pair p{5};
  assert(p.a.v == 5 && p.b.v == 6 && p.sum == 11);
}
