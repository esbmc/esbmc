int main()
{
  unsigned i = 0;
  int s = 0;
  __ESBMC_loop_invariant(i <= 3 && s == (int)i);
  while (i < 3)
  {
    int b[4];
    int *q = &b[i];
    *q = 1;
    s += *q;
    i++;
  }
  __ESBMC_assert(s == 3, "s");
}
