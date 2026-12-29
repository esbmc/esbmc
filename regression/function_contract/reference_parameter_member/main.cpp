struct A
{
  int x, y;
};

struct B
{
  A a;
  int z;
};

// a may be b.a
void set(B &b, const A &a)
{
  __ESBMC_assigns(b.a.y);
  __ESBMC_ensures(b.a.y == 1);
  b.a.y = 1;
}

int main()
{
  return 0;
}
