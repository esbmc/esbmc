// The callee loop may be skipped, so g can stay 0. Without loop-entry flags
// the inductive step assumed it ran and proved the false assertion.
unsigned nondet_uint(void);
int g;
void skip_or_spin(unsigned m)
{
  for (unsigned j = 0; j < m; j++)
    g = 1;
}
int main(void)
{
  unsigned i = 0;
  g = 0;
  while (i < 5)
    i++;
  skip_or_spin(nondet_uint() % 2);
  __ESBMC_assert(g == 1, "callee loop ran");
  return 0;
}
