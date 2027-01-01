int nondet_int();

struct S
{
  unsigned u : 3;
};

int main()
{
  struct S s;
  s.u = nondet_int();
  unsigned old = s.u;
  __ESBMC_assert(++s.u == old + 1, "no wrap");
  return 0;
}
