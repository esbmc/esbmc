long nondet_long();

struct S
{
  int i : 5;
  long l : 35;
};

int main()
{
  S s;
  s.i = 3;
  // In C++ these are lvalues.
  ++s.i = 9;
  __ESBMC_assert(s.i == 9, "assignment to ++");
  (s.i = 4) += 2;
  __ESBMC_assert(s.i == 6, "assignment to =");
  long x = nondet_long();
  if (x > -1000 && x < 1000)
    __ESBMC_assert((s.l = x) == x, "value of =");
  (s.l = 5) = 7;
  __ESBMC_assert(s.l == 7, "assignment to = of a long");
  auto y = ++s.l;
  __ESBMC_assert(sizeof(y) == 8 && y == 8, "type of ++");
  return 0;
}
