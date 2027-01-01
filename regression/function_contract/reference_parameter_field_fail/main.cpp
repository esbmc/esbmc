struct A
{
  int x, y;
};

void set(A &a, int &k)
{
  __ESBMC_requires(&k == &a.x);
  __ESBMC_assigns(a.y);
  k = 1; /* a.x, which is not in the assigns clause */
}

int main()
{
  return 0;
}
