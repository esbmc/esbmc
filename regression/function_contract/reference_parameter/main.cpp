struct S
{
  int a, b;
};

// r and s may name the same memory, so the clause needs the old s.a
void inc(int &r, const S &s, S &t)
{
  __ESBMC_requires(r > -100 && r < 100 && s.a >= 0 && s.a < 100);
  __ESBMC_assigns(r);
  __ESBMC_ensures(r == __ESBMC_old(r) + __ESBMC_old(s.a));
  if (s.b != t.b)
    r += s.a;
  else
    r = s.a + r;
}

int main()
{
  return 0;
}
