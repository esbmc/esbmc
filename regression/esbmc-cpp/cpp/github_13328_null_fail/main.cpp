int nondet_int();

struct A
{
  int h;
};

struct B
{
  int g;
  A t;
};

int main()
{
  B x{1, {0}}, y{1, {0}};
  int c = nondet_int();
  B *p = c == 0 ? &x : c == 1 ? &y : nullptr;
  int &r = (p->*(&B::t)).h; // binding needs an object at p
  r = 5;
}
